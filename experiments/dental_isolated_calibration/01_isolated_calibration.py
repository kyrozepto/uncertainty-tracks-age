"""Notebook 22 -- F0091 dental refits with a calibration split isolated from training and selection (GPU T4 x2).

Question : the published dental heads chose their checkpoint on all 520 validation images, and the
           conformal tau was then fitted on 260 of those, so internal coverage was empirical rather
           than guaranteed. Do the paper's dental readings survive when calibration images never
           touch training or checkpoint selection, and each person sits in one subset only?
Arms     : ISO_{M2,M3,CORAL,DEX,LAPLACE}_seed{seed} in configs/research/f0091_isolated_calibration.yaml.
           Each resolves to the published recipe of that head and seed (gated in Cell 3); only
           split.calib_seed and split.group_file differ:
             calib  the 260 images of the published calibration half, never read by the run
             val    the other 259 validation images: val_mae checkpoint selection, later scale fitting
             test   the published 521 test images, unchanged
             train  4,149 images: 12 copies of test or validation persons are excluded
Order    : (1) recipe and partition gates. (2) DDP preflight. (3) train the five heads of this seed.
           (4) export val/calib/test/BRAR with a reproduction gate. (5) BRAR labels are opened only
           after this seed's BRAR estimates are frozen and hashed.
Consumes : panocnn-repo, panocnn-data-v1, brar-external-kaggle; on continuation, this kernel's own
           previous output.
Produces : /kaggle/working/runs/ISO_{HEAD}_seed{seed}/      training runs
           /kaggle/working/f0091/preds/ISO_{HEAD}_s{seed}_{val,calib,test,brar}.npz, _brar_age.npy
           /kaggle/working/f0091/manifest_s{seed}.json
           /kaggle/working/F0091_CONTINUE_s{seed}.txt
Split    : one kernel per seed (RUN_SEED below, set by push_isolated_calibration.py --seed).
Runtime  : about 1.7 h per fit on T4 x2, five fits, so a seed usually needs one continuation.

W&B is optional: with no WANDB_API_KEY secret the fits run with logging.wandb=false.
"""

# %% Cell 1 -- W&B key (optional)
import os
import time

SESSION_START = time.time()
SESSION_HOURS = 11.0
OWNER = "bahiskaraananda"

USE_WANDB = False
try:
    from kaggle_secrets import UserSecretsClient

    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
    USE_WANDB = True
except Exception:  # noqa: BLE001 -- W&B is optional; training logs stay in the run folder
    os.environ["WANDB_MODE"] = "disabled"
print("W&B", "on" if USE_WANDB else "off (no WANDB_API_KEY secret)")

# %% Cell 2 -- inputs and package dependencies
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def find_input(slug: str, *, required: bool = True) -> Path | None:
    root = Path("/kaggle/input")
    for candidate in (root / slug, root / OWNER / slug, root / "datasets" / OWNER / slug,
                      root / "notebooks" / OWNER / slug):
        if candidate.is_dir():
            return candidate
    matches = sorted(p for p in root.glob(f"**/{slug}") if p.is_dir())
    if matches:
        return matches[0]
    if not required:
        return None
    raise FileNotFoundError(f"{slug!r} is not mounted. Attached: {sorted(p.name for p in root.iterdir())}")


REPO = find_input("panocnn-repo")
CACHE = find_input("panocnn-data-v1") / "cache"
BRAR = find_input("brar-external-kaggle")
sys.path.insert(0, str(REPO))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")],
               check=True)
for name, path in (("repo", REPO), ("cache", CACHE), ("brar", BRAR)):
    print(f"{name:6s}: {path}")

# %% Cell 3 -- imports, recipe and partition gates, pretrained weights
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402

from panocnn.exp.staging import discover, mounted_runs_roots  # noqa: E402
from panocnn.config import config_hash  # noqa: E402
from panocnn.data.dataset import build_dataloader, build_dataset  # noqa: E402
from panocnn.data.offline import CacheSpec, TargetSize, build_cache  # noqa: E402
from panocnn.data.splits import CALIBRATION, read_split, resolve_split  # noqa: E402
from panocnn.eval.predict import iter_predictions, run_prediction  # noqa: E402
from panocnn.exp import literature_benchmark as b1  # noqa: E402
from panocnn.exp.external_age import read_labels, sha256_bytes, stage_blind, staged_rows  # noqa: E402
from panocnn.exp.sweep import load_sweep  # noqa: E402
from panocnn.models.model import build_model  # noqa: E402
from panocnn.platform import kaggle_overrides  # noqa: E402
from panocnn.train.checkpoint import load_model_weights  # noqa: E402
from panocnn.train.tracking import sync_offline_runs  # noqa: E402
from panocnn.utils import sha256_file, write_json  # noqa: E402


class GateError(RuntimeError):
    """The run cannot proceed exactly as registered in F0091."""


print("timm", timm.__version__, "| torch", torch.__version__)
assert torch.cuda.device_count() >= 2, "F0091 requires T4 x2 (effective batch 64, as published)"
DEVICE = "cuda"

WORK = Path("/kaggle/working")
RUNS = WORK / "runs"
OUT = WORK / "f0091"
PREDS = OUT / "preds"
SCRATCH = WORK / "_scratch"
for directory in (RUNS, OUT, PREDS, SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
TUNE_CAL_SEED = 20261206
REPRODUCTION_LIMIT_YEARS = 0.05
RUN_SEED = 42                        # replaced by push_isolated_calibration.py --seed
assert RUN_SEED in (42, 1337, 2718), RUN_SEED
HEADS = ("M2", "M3", "CORAL", "DEX", "LAPLACE")
EXPECTED = {"train": 4149, "val": 259, CALIBRATION: 260, "test": 521, "excluded": 13}

SWEEP_PATH = REPO / "configs/research/f0091_isolated_calibration.yaml"
SWEEP = load_sweep(SWEEP_PATH)
OVERRIDES = tuple(kaggle_overrides(CACHE, run_dir=RUNS)) + ("data.num_workers=2", "data.pin_memory=true") \
    + (() if USE_WANDB else ("logging.wandb=false",))


def cid_of(head: str) -> str:
    return f"ISO_{head}_seed{RUN_SEED}"


def key_of(head: str) -> str:
    return f"ISO_{head}_s{RUN_SEED}"


def original(head: str):
    """The sweep and cell the paper's fit of this head and seed was trained from."""
    s = RUN_SEED
    if head == "M2":
        return ("configs/sweeps/layer1_main.yaml", "M2_dldl_fixed") if s == 42 else \
            ("configs/sweeps/r1_seed_variance.yaml", f"R1_seed{s}")
    if head == "M3":
        return ("configs/sweeps/layer1_main.yaml", "M3_dldl_adaptive") if s == 42 else \
            ("configs/sweeps/r2_seed_variance_adaptive.yaml", f"R2_seed{s}")
    if head in ("CORAL", "DEX"):
        return ("configs/research/b1_literature_benchmark.yaml", f"B1_{head}") if s == 42 else \
            ("configs/research/s1_dental_seeds.yaml", f"S1_{head}_seed{s}")
    return "configs/research/f0090_laplace_nll.yaml", f"H1_LAPLACE_seed{s}"


def flat(obj, prefix: str = "") -> dict:
    out = {}
    for k, v in (dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


ALLOWED_DIFF = {"id", "logging.project", "logging.group", "logging.name", "logging.run_name",
                "split.calib_seed", "split.group_file"}
for head in HEADS:
    sweep_path, cell = original(head)
    a = flat(load_sweep(REPO / sweep_path).cell(cell).resolve(()))
    b = flat(SWEEP.cell(cid_of(head)).resolve(()))
    extra = {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - ALLOWED_DIFF
    if extra:
        raise GateError(f"{cid_of(head)} departs from {cell}: { {k: (a.get(k), b.get(k)) for k in extra} }")
print("F0091 recipes differ from the published cells in split isolation and logging only")

if sha256_file(CACHE / "metadata.csv") != METADATA_SHA256:
    raise GateError("panocnn-data-v1 metadata SHA-256 drifted")
TABLE, split_file = resolve_split(SWEEP.cell(cid_of(HEADS[0])).resolve(OVERRIDES))
if sha256_file(Path(split_file)) != SPLIT_A_SHA256:
    raise GateError("Protocol A split SHA-256 drifted")
counts = {s: sum(r.subset == s for r in TABLE.rows) for s in EXPECTED}
if counts != EXPECTED:
    raise GateError(f"isolated partition counts {counts} != {EXPECTED}")
published_val = [r.id for r in read_split(split_file).rows if r.subset == "val"]
ranked = sorted(published_val, key=lambda i: hashlib.sha256(f"{TUNE_CAL_SEED}:{i}".encode()).hexdigest())
if {r.id for r in TABLE.rows if r.subset == CALIBRATION} != set(ranked[len(ranked) // 2:]):
    raise GateError("calibration rows are not the published calibration half")
print("metadata, Protocol A split and isolated partitions verified:", counts)

if USE_WANDB:
    assert wandb.login(key=os.environ["WANDB_API_KEY"], verify=True), "W&B rejected WANDB_API_KEY"
timm.create_model("resnext50_32x4d.fb_swsl_ig1b_ft_in1k", pretrained=True, num_classes=0)

# %% Cell 4 -- stage this kernel's previous session (continuation) and state
for cid, source in sorted(discover(mounted_runs_roots()).items()):
    if cid.startswith("ISO_") and cid.endswith(f"_seed{RUN_SEED}") and not (RUNS / cid).exists():
        shutil.copytree(source, RUNS / cid)
        print(f"staged {cid} from {source}")
for found in sorted(Path("/kaggle/input").glob(f"**/f0091/preds/ISO_*_s{RUN_SEED}_*")):
    if not (PREDS / found.name).exists():
        shutil.copy2(found, PREDS / found.name)
prev_manifest = sorted(Path("/kaggle/input").glob(f"**/f0091/manifest_s{RUN_SEED}.json"))
MANIFEST = json.loads(prev_manifest[0].read_text()) if prev_manifest else {"finding": "F0091", "models": {}}


def save_manifest() -> None:
    write_json(OUT / f"manifest_s{RUN_SEED}.json", MANIFEST)


# %% Cell 5 -- helpers: training, inference, export
def remaining_seconds() -> float:
    return SESSION_HOURS * 3600.0 - (time.time() - SESSION_START)


def run_cell_train(cid: str, extra: tuple[str, ...] = ()) -> int | None:
    """Train or resume one cell under 2xT4 DDP, stopping before the session ends."""
    budget = remaining_seconds() - 45 * 60          # keep time for the export and labels
    if budget < 20 * 60:
        print(f"budget low ({remaining_seconds() / 60:.0f} min left); deferring {cid}")
        return None
    command = [sys.executable, "-m", "panocnn", "run-sweep", "--sweep", str(SWEEP_PATH), "--resume",
               *OVERRIDES, *extra, "--only", cid]
    print(f"[{(time.time() - SESSION_START) / 3600:.2f} h] training {cid}", flush=True)
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True)
    try:
        return process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print(f"budget reached during {cid}; SIGTERM so the checkpoint saves", flush=True)
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return None


def resolved(cid: str, cache_root: Path | None = None):
    base = OVERRIDES
    if cache_root is not None:
        base = (f"paths.cache_root={cache_root.as_posix()}", "data.num_workers=2")
    return SWEEP.cell(cid).resolve(tuple(base))


def infer(cid: str, rows, cache_root: Path | None = None) -> dict:
    """One deterministic pass of best.pt (code path of panocnn-b1-uncertainty and F0090)."""
    cfg = resolved(cid, cache_root)
    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data,
                              cfg.train.batch_size, shuffle=False)
    net = build_model(cfg.model)
    load_model_weights(net, RUNS / cid / "checkpoints" / "best.pt")
    out_rows, chunks = [], []
    for chunk, probs in iter_predictions(net, loader, device=DEVICE):
        out_rows += chunk
        if probs is not None:
            chunks.append(probs.numpy().astype(np.float64))
    probs = np.concatenate(chunks, axis=0)
    centers = np.asarray(cfg.model.bins.centers, dtype=np.float64)
    for owner in (net, getattr(net, "head", None)):
        if centers.shape[0] != probs.shape[1] and owner is not None and hasattr(owner, "centers"):
            centers = owner.centers.detach().cpu().double().numpy()
    if centers.shape[0] != probs.shape[1]:
        raise GateError(f"{cid}: {probs.shape[1]} probabilities but {centers.shape[0]} bin centres")
    probs = probs / probs.sum(axis=1, keepdims=True)
    del net
    torch.cuda.empty_cache()
    s = np.array([r.s for r in out_rows], dtype=float)
    if not np.all(np.isfinite(s)) or s.min() <= 0:
        raise GateError(f"{cid}: non-positive or non-finite spread")
    sigma = np.array([np.nan if r.sigma is None else r.sigma for r in out_rows], dtype=float)
    return {"ids": [r.id for r in out_rows], "a_hat": np.array([r.a_hat for r in out_rows]),
            "s": s, "sigma": sigma, "probs": probs, "centers": centers}


def save_pred(key: str, subset: str, pred: dict, ages=None) -> Path:
    path = PREDS / f"{key}_{subset}.npz"
    np.savez_compressed(path, ids=np.array(pred["ids"], dtype=np.str_), a_hat=pred["a_hat"], s=pred["s"],
                        sigma=pred["sigma"], probs=pred["probs"].astype(np.float16), centers=pred["centers"],
                        **({} if ages is None else {"age": ages}))
    return path


ROWS = {s: [r for r in TABLE.rows if r.subset == s] for s in ("val", CALIBRATION, "test")}
AGE = {s: {r.id: float(r.age) for r in v} for s, v in ROWS.items()}

# BRAR is staged and cached once, blind (labels are not read until Cell 8)
with (BRAR / "checksums.csv").open(encoding="utf-8-sig", newline="") as handle:
    expected_sha = {r["file"]: r["sha256"] for r in csv.DictReader(handle)}
images = sorted(BRAR.glob("**/patient_image_*.jpg"))
if {p.name for p in images} != set(expected_sha):
    raise GateError("mounted BRAR images are not the prepared set")
for path in images:
    if sha256_bytes(path.read_bytes()) != expected_sha[path.name]:
        raise GateError(f"{path.name}: checksum mismatch")
MAPPING = stage_blind(images, SCRATCH / "brar_stage")
BRAR_CACHE = SCRATCH / "brar_cache"
build_cache(CacheSpec(source_dirs=(SCRATCH / "brar_stage",), output_dir=BRAR_CACHE,
                      targets=(TargetSize(768, 384),)))
BRAR_ROWS = staged_rows(MAPPING)
SOURCE_OF = {m["id"]: m["source"] for m in MAPPING}
assert len(BRAR_ROWS) == 988, len(BRAR_ROWS)


def export(head: str) -> None:
    """val/calib/test/BRAR predictions with a reproduction gate on the run's own test table."""
    cid, key = cid_of(head), key_of(head)
    subsets = ("val", CALIBRATION, "test", "brar")
    if key in MANIFEST["models"] and all((PREDS / f"{key}_{s}.npz").is_file() for s in subsets):
        print(f"{key}: already exported")
        return
    run_dir = RUNS / cid
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config_hash"] != config_hash(resolved(cid)):
        raise GateError(f"{cid}: config hash {manifest['config_hash'][:12]} is not the expected run")
    if manifest["split"]["split_sha256"] != SPLIT_A_SHA256:
        raise GateError(f"{cid}: trained on another split")
    gap = float("nan")
    for subset in ("val", CALIBRATION, "test"):
        pred = infer(cid, ROWS[subset])
        save_pred(key, subset, pred, np.array([AGE[subset][i] for i in pred["ids"]]))
        if subset == "test":
            with (run_dir / "predictions_test.csv").open(encoding="utf-8-sig", newline="") as handle:
                stored = {r["id"]: float(r["a_hat"]) for r in csv.DictReader(handle)}
            gap = max(abs(a - stored[i]) for i, a in zip(pred["ids"], pred["a_hat"], strict=True))
            if gap > REPRODUCTION_LIMIT_YEARS:
                raise GateError(f"{cid}: re-inference differs from the run's test table by {gap:.4f} y")
    brar = infer(cid, BRAR_ROWS, cache_root=BRAR_CACHE)
    brar["ids"] = [SOURCE_OF[i] for i in brar["ids"]]
    digest = sha256_bytes(save_pred(key, "brar", brar).read_bytes())
    MANIFEST["models"][key] = {"cell": cid, "config_hash": manifest["config_hash"],
                               "reproduction_gap_test": float(gap), "brar_blind_sha256": digest}
    save_manifest()
    print(f"{key}: exported, test gap {gap:.4f} y", flush=True)


# %% Cell 6 -- DDP preflight, then train and export each head of this seed
if not MANIFEST.get("preflight_ok"):
    pre = SCRATCH / "preflight"
    code = run_cell_train(cid_of(HEADS[0]), (f"paths.runs_dir={pre.as_posix()}", "train.epochs=1",
                                             "train.limit_batches=4", "logging.wandb=false"))
    if code != 0:
        raise GateError(f"DDP preflight failed (exit {code})")
    shutil.rmtree(pre, ignore_errors=True)
    MANIFEST["preflight_ok"] = True
    save_manifest()
    print("2xT4 DDP preflight passed", flush=True)

for head in HEADS:
    cid = cid_of(head)
    if not b1.finished(RUNS / cid):
        code = run_cell_train(cid)
        if code not in (None, 0):
            raise RuntimeError(f"{cid}: training failed with exit code {code}")
    if b1.finished(RUNS / cid):
        if not (RUNS / cid / "predictions_test.csv").is_file():
            run_prediction(resolved(cid), run_dir=RUNS / cid, subset="test", save_distributions=True)
        export(head)
        latest = RUNS / cid / "checkpoints" / "latest.pt"
        if latest.is_file():
            latest.unlink()
    else:
        print(f"{cid}: unfinished, continue in the next session")
        break

# %% Cell 7 -- open BRAR labels only when every head of this seed is exported and frozen
DONE = all(key_of(h) in MANIFEST["models"] for h in HEADS)
if DONE and not MANIFEST.get("labels_opened"):
    MANIFEST["brar_frozen_sha256"] = {key_of(h): MANIFEST["models"][key_of(h)]["brar_blind_sha256"]
                                      for h in HEADS}
    labels = read_labels(next(BRAR.glob("**/meta_data.csv")))
    for head in HEADS:
        ids = np.load(PREDS / f"{key_of(head)}_brar.npz")["ids"]
        np.save(PREDS / f"{key_of(head)}_brar_age.npy", np.array([labels[str(i)]["age"] for i in ids]))
    MANIFEST["labels_opened"] = True
    save_manifest()
    print("BRAR estimates frozen:", MANIFEST["brar_frozen_sha256"])

# %% Cell 8 -- sync W&B, hand-off
if USE_WANDB:
    sync_offline_runs(RUNS)
shutil.rmtree(SCRATCH, ignore_errors=True)

done = DONE and MANIFEST.get("labels_opened", False)
slug = f"panocnn-f0091-isolated-calib-s{RUN_SEED}"
next_action = (f"F0091 SEED {RUN_SEED} COMPLETE -- download with "
               f"`kaggle kernels output {OWNER}/{slug} -p result/nb22/f0091`"
               if done else f"python experiments/dental_isolated_calibration/push_isolated_calibration.py --seed {RUN_SEED} --continue")
(WORK / f"F0091_CONTINUE_s{RUN_SEED}.txt").write_text(f"Next action: {next_action}\n", encoding="utf-8")
print(json.dumps({"hours": round((time.time() - SESSION_START) / 3600, 2), "done": done,
                  "finished": [h for h in HEADS if key_of(h) in MANIFEST["models"]],
                  "next": next_action}, indent=2))
