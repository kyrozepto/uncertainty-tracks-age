"""Notebook 18a -- OpenBHB CAT12 grey-matter packing (D2 second imaging task, CPU only).

Streams only `sub-*_preproc-cat12vbm_desc-gm_T1w.npy` (1x121x145x121, float64, ~17 MB each)
from the Hugging Face dataset `benoit-dufumier/openBHB` at a pinned revision. Each volume is
cropped to a fixed brain box, quantised to uint8 with one global scale, and written into one
memory-mapped array per official split. Raw downloads are deleted immediately, so the
370 GB repository never lands on disk. Output (~6-7 GB) is this kernel's /kaggle/working.

Splits are the official OpenBHB labels in participants.tsv:
train 3227, internal_test 362 (sites seen in train), external_test 395 (5 of 6 sites unseen).

Push with:
    python experiments/brain_mri/push_openbhb.py              # first session
    python experiments/brain_mri/push_openbhb.py --continue   # resume if the time budget ran out
"""

# %% Cell 1 -- configuration
import os
import time

SESSION_START = time.time()
SESSION_HOURS = 11.0
REPO_ID = "benoit-dufumier/openBHB"
REVISION = "db110bd518a1436d346a45a659e48b490981ee04"  # pinned 2026-12-03
SPLITS = ("train", "internal_test", "external_test")
SRC_SHAPE = (1, 121, 145, 121)
PROBE_N = 160          # subjects used to fix the crop box and the quantisation scale
CROP_MARGIN = 3        # voxels added around the probe union bounding box
WORKERS = 8
RESERVE_MIN = 25       # stop submitting downloads when this many minutes remain

# %% Cell 2 -- dependencies, folders, optional HF token
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.23"], check=True)
import numpy as np  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

try:
    from kaggle_secrets import UserSecretsClient

    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN attached (higher rate limit)")
except Exception:  # noqa: BLE001
    print("no HF_TOKEN secret; anonymous download (public dataset)")
TOKEN = os.environ.get("HF_TOKEN") or None

OUT = Path("/kaggle/working/openbhb")
TMP = Path("/tmp/openbhb_dl")
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)


def fetch(filename: str, dest: Path, retries: int = 6) -> Path:
    """Download one repo file into `dest` with exponential backoff."""
    for attempt in range(retries):
        try:
            return Path(
                hf_hub_download(
                    REPO_ID, filename, repo_type="dataset", revision=REVISION,
                    local_dir=dest, token=TOKEN,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = min(300, 10 * 2**attempt)
            print(f"retry {attempt + 1} for {filename} in {wait}s ({type(exc).__name__}: {exc})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def gm_path(pid: str, split: str) -> str:
    folder = "train" if split == "train" else "val"
    return f"{folder}/derivatives/sub-{pid}/ses-1/sub-{pid}_preproc-cat12vbm_desc-gm_T1w.npy"


def sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# %% Cell 3 -- metadata files and row assignment
META_FILES = [
    "participants.tsv",
    "qc.tsv",
    "README.md",
    "resource/resources.json",
    "resource/cat12vbm_labels.txt",
    "train/derivatives/cat12vbm_roi/cat12vbm_roi_features.csv",
    "val/derivatives/cat12vbm_roi/cat12vbm_roi_features.csv",
]
for name in META_FILES:
    target = OUT / "meta" / name.replace("/derivatives/cat12vbm_roi/", "_")
    if target.is_file():
        continue
    try:
        src = fetch(name, TMP / "meta")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    except Exception as exc:  # noqa: BLE001
        if name in ("participants.tsv", "resource/resources.json"):
            raise
        print(f"optional {name} unavailable: {exc}")

participants = list(csv.DictReader(open(OUT / "meta" / "participants.tsv"), delimiter="\t"))
qc = {r["participant_id"]: r for r in csv.DictReader(open(OUT / "meta" / "qc.tsv"), delimiter="\t")} \
    if (OUT / "meta" / "qc.tsv").is_file() else {}
resources = json.load(open(OUT / "meta" / "resource" / "resources.json"))
assert tuple(resources["vbm"]["shape"][1:]) == SRC_SHAPE, resources["vbm"]["shape"]
assert len({r["participant_id"] for r in participants}) == len(participants), "duplicate participant ids"

rows = {s: [r for r in participants if r["split"] == s] for s in SPLITS}
counts = {s: len(v) for s, v in rows.items()}
print("split counts", counts)
assert counts == {"train": 3227, "internal_test": 362, "external_test": 395}, counts


# %% Cell 4 -- resume from a previous session (--continue mounts this kernel's last output)
def find_previous() -> Path | None:
    root = Path("/kaggle/input")
    hits = sorted(root.glob("**/openbhb/manifest.json")) if root.is_dir() else []
    return hits[0].parent if hits else None


prev = find_previous()
if prev is not None and not (OUT / "manifest.json").is_file():
    print(f"resuming from {prev}")
    for item in prev.iterdir():
        dst = OUT / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copyfile(item, dst)

# %% Cell 5 -- probe: fix crop box and global quantisation scale
manifest_path = OUT / "manifest.json"
if manifest_path.is_file():
    manifest = json.load(open(manifest_path))
    print("using frozen crop box and scale from manifest")
else:
    rng = np.random.default_rng(20261203)
    pool = [(r["participant_id"], r["split"]) for r in participants]
    probe = [pool[i] for i in rng.choice(len(pool), PROBE_N, replace=False)]
    lo = np.array([10**6] * 3)
    hi = np.array([-1] * 3)
    maxima, p9999 = [], []

    def probe_one(item):
        pid, split = item
        path = fetch(gm_path(pid, split), TMP / "probe")
        vol = np.load(path).reshape(SRC_SHAPE)[0]
        path.unlink()
        nz = np.argwhere(vol > 0)
        return nz.min(0), nz.max(0), float(vol.max()), float(np.percentile(vol[vol > 0], 99.99))

    with ThreadPoolExecutor(WORKERS) as ex:
        for a, b, m, p in ex.map(probe_one, probe):
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            maxima.append(m)
            p9999.append(p)
    lo = np.maximum(lo - CROP_MARGIN, 0)
    hi = np.minimum(hi + CROP_MARGIN, np.array(SRC_SHAPE[1:]) - 1)
    vmax = float(max(maxima)) * 1.10  # headroom; clipping above this is counted per subject
    manifest = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "source_file": "sub-*_preproc-cat12vbm_desc-gm_T1w.npy",
        "source_shape": list(SRC_SHAPE),
        "crop_lo": lo.tolist(),
        "crop_hi_inclusive": hi.tolist(),
        "dtype": "uint8",
        "scale": vmax / 255.0,  # value = uint8 * scale
        "probe_n": PROBE_N,
        "probe_max": float(max(maxima)),
        "probe_p9999_median": float(np.median(p9999)),
        "seed": 20261203,
    }
    json.dump(manifest, open(manifest_path, "w"), indent=2)
    print(json.dumps(manifest, indent=2))

LO = np.array(manifest["crop_lo"])
HI = np.array(manifest["crop_hi_inclusive"]) + 1
CROP_SHAPE = tuple(int(v) for v in HI - LO)
SCALE = float(manifest["scale"])
print("crop shape", CROP_SHAPE, "MB per subject", np.prod(CROP_SHAPE) / 1e6)

# %% Cell 6 -- packing into one memmap per split
arrays, done, stats = {}, {}, {}
for s in SPLITS:
    path = OUT / f"{s}_gm_u8.npy"
    mode = "r+" if path.is_file() else "w+"
    arrays[s] = np.lib.format.open_memmap(path, mode=mode, dtype=np.uint8, shape=(counts[s], *CROP_SHAPE))
    done_path = OUT / f"{s}_done.npy"
    done[s] = np.load(done_path) if done_path.is_file() else np.zeros(counts[s], bool)
    stats_path = OUT / f"{s}_stats.json"
    stats[s] = json.load(open(stats_path)) if stats_path.is_file() else {}

lock = threading.Lock()


def remaining_min() -> float:
    return (SESSION_HOURS * 3600 - (time.time() - SESSION_START)) / 60


def pack_one(split: str, idx: int, pid: str) -> tuple[str, int, dict]:
    path = fetch(gm_path(pid, split), TMP / split)
    digest = sha256_bytes(path)
    vol = np.load(path).reshape(SRC_SHAPE)[0].astype(np.float64)
    path.unlink()
    total = float(vol.sum())
    crop = vol[LO[0]:HI[0], LO[1]:HI[1], LO[2]:HI[2]]
    outside = 1.0 - float(crop.sum()) / total if total > 0 else 0.0
    q = np.rint(crop / SCALE)
    clipped = float((q > 255).mean())
    q = np.clip(q, 0, 255).astype(np.uint8)
    arrays[split][idx] = q
    err = float(np.abs(q * SCALE - crop).max())
    return split, idx, {
        "participant_id": pid, "src_sha256": digest, "outside_mass": outside,
        "clip_frac": clipped, "max_abs_quant_err": err, "src_max": float(vol.max()),
    }


todo = [(s, i, r["participant_id"]) for s in SPLITS for i, r in enumerate(rows[s]) if not done[s][i]]
print(f"{len(todo)} volumes to pack, {remaining_min():.0f} min left", flush=True)
n_ok, t0, last_flush = 0, time.time(), time.time()
failures: list[str] = []


def flush() -> None:
    for s in SPLITS:
        arrays[s].flush()
        np.save(OUT / f"{s}_done.npy", done[s])
        json.dump(stats[s], open(OUT / f"{s}_stats.json", "w"))


with ThreadPoolExecutor(WORKERS) as ex:
    it = iter(todo)
    futures = set()
    stop = False
    while True:
        while not stop and len(futures) < WORKERS * 2:
            if remaining_min() < RESERVE_MIN:
                stop = True
                print("time budget reached; finishing in-flight downloads", flush=True)
                break
            nxt = next(it, None)
            if nxt is None:
                stop = True
                break
            futures.add(ex.submit(pack_one, *nxt))
        if not futures:
            break
        fut = next(as_completed(futures))
        futures.remove(fut)
        try:
            split, idx, info = fut.result()
        except Exception as exc:  # noqa: BLE001 -- left unpacked; the next session retries it
            failures.append(repr(exc))
            print(f"FAILED ({len(failures)}): {exc!r}", flush=True)
            if len(failures) > 50:
                stop = True
            continue
        with lock:
            done[split][idx] = True
            stats[split][str(idx)] = info
        n_ok += 1
        if n_ok % 100 == 0:
            rate = n_ok / (time.time() - t0)
            left = sum(int((~done[s]).sum()) for s in SPLITS)
            print(f"{n_ok} packed, {rate:.2f}/s, {left} left, ~{left / max(rate, 1e-9) / 60:.0f} min", flush=True)
        if time.time() - last_flush > 600:
            flush()
            last_flush = time.time()
flush()

# %% Cell 7 -- metadata.csv, integrity summary, continuation file
fields = ["participant_id", "split", "row", "age", "sex", "site", "study", "siteXacq",
          "magnetic_field_strength", "acquisition_setting", "tiv", "gmv", "wmv", "csfv",
          "reconall-euler", "cat12vbm-iqr", "cat12vbm-ncr", "packed", "src_sha256",
          "outside_mass", "clip_frac", "max_abs_quant_err"]
with open(OUT / "metadata.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for s in SPLITS:
        for i, r in enumerate(rows[s]):
            info = stats[s].get(str(i), {})
            w.writerow({**r, **qc.get(r["participant_id"], {}), **info, "split": s, "row": i,
                        "packed": bool(done[s][i])})

summary = {}
for s in SPLITS:
    infos = list(stats[s].values())
    summary[s] = {
        "n": counts[s],
        "packed": int(done[s].sum()),
        "max_outside_mass": max((x["outside_mass"] for x in infos), default=None),
        "max_clip_frac": max((x["clip_frac"] for x in infos), default=None),
        "max_quant_err": max((x["max_abs_quant_err"] for x in infos), default=None),
    }
manifest["crop_shape"] = list(CROP_SHAPE)
manifest["summary"] = summary
json.dump(manifest, open(manifest_path, "w"), indent=2)
print(json.dumps(summary, indent=2))

complete = all(done[s].all() for s in SPLITS)
if complete:
    worst = max(summary[s]["max_outside_mass"] for s in SPLITS)
    print(f"worst brain mass outside crop box: {worst:.2e}")
    for s in SPLITS:
        (OUT / f"{s}_done.npy").unlink(missing_ok=True)
        (OUT / f"{s}_stats.json").unlink(missing_ok=True)
next_cmd = "OPENBHB PACKING COMPLETE" if complete else "python experiments/brain_mri/push_openbhb.py --continue"
(Path("/kaggle/working") / "OPENBHB_CONTINUE.txt").write_text(
    f"Next action: {next_cmd}\nPacked: { {s: int(done[s].sum()) for s in SPLITS} } of {counts}\n",
    encoding="utf-8",
)
shutil.rmtree(TMP, ignore_errors=True)
print("Next action:", next_cmd)
