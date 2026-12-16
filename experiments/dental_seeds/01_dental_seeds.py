"""Notebook 19 -- S1 dental multi-seed replication for the TMI uncertainty audit (F0049).

Question : do the dental audit results (mechanism, width of age + residual u vs age-only, band
           coverage, referral) hold over three training seeds for M2, M3, CORAL and DEX?
Seeds    : 42 is not re-run here. Its val/test/BRAR predictions are result/nb17/b1_unc/preds,
           written by the same inference code (`iter_predictions`) in panocnn-b1-uncertainty.
           1337 and 2718:
             M2 DLDL fixed     = R1_seed1337 / R1_seed2718     (mounted, F0011)
             M3 DLDL adaptive  = R2_seed1337 / R2_seed2718     (mounted, F0018)
             CORAL             = S1_CORAL_seed1337 / _seed2718 (trained here)
             DEX               = S1_DEX_seed1337 / _seed2718   (trained here)
Recipe   : configs/research/s1_dental_seeds.yaml = the B1_CORAL / B1_DEX recipe of F0047 with the
           seed changed. Cell 7 checks that the resolved configs differ in seed and logging alone.
Order    : (1) export the four mounted DLDL models, which checks the export path before any GPU
           hour is spent on training. (2) DDP preflight, then train the four S1 cells.
           (3) export them. (4) BRAR labels are opened only after every BRAR estimate is
           frozen and hashed.
Consumes : panocnn-repo, panocnn-data-v1, brar-external-kaggle, kernel outputs
           panocnn-nb2-train12-r1-seed1337-r1-seed2718, panocnn-nb2-train14-r2-3-seed1337-r2-3-seed2718,
           and on continuation sessions this kernel's own previous output.
Produces : /kaggle/working/runs/S1_*/           training runs (W&B project panocnn-exp, group S1_dental_seeds)
           /kaggle/working/s1/preds/            {MODEL}_s{seed}_{val,test,brar}.npz, {MODEL}_s{seed}_brar_age.npy
           /kaggle/working/s1/manifest_s{seed}.json  config hashes, reproduction gaps, frozen BRAR digest
           /kaggle/working/S1_CONTINUE_s{seed}.txt   next-session instruction
Split    : one kernel per training seed (RUN_SEED below, set by push_dental_seeds.py --seed),
           panocnn-s1-dental-seeds-s1337 and -s2718, so both run at once. Each exports M2/M3 of
           its seed and trains CORAL + DEX of its seed. Prediction files carry the seed, so both
           outputs download into one folder for the analysis.
Runtime  : GPU T4 x2, about 1.7 h per fit (80 epochs x ~74 s), so about 3.5-4 h per kernel.

Needs the WANDB_API_KEY secret (Add-ons -> Secrets). Cell 1 fails fast without it, by design.
"""

# %% Cell 1 -- W&B key gate first (stops immediately if the secret is not attached)
import os
import time

SESSION_START = time.time()
SESSION_HOURS = 11.0
OWNER = "bahiskaraananda"

try:
    from kaggle_secrets import UserSecretsClient

    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
except Exception as exc:  # noqa: BLE001
    raise RuntimeError(
        "attach the WANDB_API_KEY secret (Add-ons -> Secrets), then click Save & Run All"
    ) from exc
print("W&B key present")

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

# %% Cell 3 -- imports, provenance gates, W&B login, pretrained weights
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402

from panocnn.exp.staging import discover, mounted_runs_roots  # noqa: E402
from panocnn.config import config_hash  # noqa: E402
from panocnn.data.dataset import build_dataloader, build_dataset  # noqa: E402
from panocnn.data.offline import CacheSpec, TargetSize, build_cache  # noqa: E402
from panocnn.data.splits import resolve_split  # noqa: E402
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
    """The run cannot proceed exactly as registered in F0049."""


print("timm", timm.__version__, "| torch", torch.__version__)
assert torch.cuda.device_count() >= 2, "S1 requires T4 x2 (effective batch 64, as in F0047)"
DEVICE = "cuda"

WORK = Path("/kaggle/working")
RUNS = WORK / "runs"
OUT = WORK / "s1"
PREDS = OUT / "preds"
SCRATCH = WORK / "_scratch"
for directory in (RUNS, OUT, PREDS, SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
REPRODUCTION_LIMIT_YEARS = 0.05
RUN_SEED = 1337                      # replaced by push_dental_seeds.py --seed
assert RUN_SEED in (1337, 2718), RUN_SEED
SEEDS = (RUN_SEED,)

S1_SWEEP_PATH = REPO / "configs/research/s1_dental_seeds.yaml"
S1_SWEEP = load_sweep(S1_SWEEP_PATH)
B1_SWEEP = load_sweep(REPO / "configs/research/b1_literature_benchmark.yaml")
R1_SWEEP = load_sweep(REPO / "configs/sweeps/r1_seed_variance.yaml")
R2_SWEEP = load_sweep(REPO / "configs/sweeps/r2_seed_variance_adaptive.yaml")

# model, seed -> (sweep, cell id, origin)
CELLS = {}
for seed in SEEDS:
    CELLS[("M2_dldl_fixed", seed)] = (R1_SWEEP, f"R1_seed{seed}", "mounted")
    CELLS[("M3_dldl_adaptive", seed)] = (R2_SWEEP, f"R2_seed{seed}", "mounted")
    CELLS[("B1_CORAL", seed)] = (S1_SWEEP, f"S1_CORAL_seed{seed}", "trained")
    CELLS[("B1_DEX", seed)] = (S1_SWEEP, f"S1_DEX_seed{seed}", "trained")
# Recorded in the F0011 / F0018 run manifests; a mounted checkpoint must be that run.
EXPECTED_MOUNTED_HASHES = {
    "R1_seed1337": "906c321956bf2c9448205362f7efdca17923e5b04fcee999767e76e46c66f3d5",
    "R1_seed2718": "e2c537a47de9c1e4ee23a8310010ad86d183070aba9b047db78d7a5c83fc117c",
    "R2_seed1337": "cd0be94bb50f07454661af1dc24628bba932dd98e18c01ddf5747bf3569d1752",
    "R2_seed2718": "74916aa1732f27c084d6b68a32798220beb626f4f113763d274e945289d2aa93",
}

OVERRIDES = tuple(kaggle_overrides(CACHE, run_dir=RUNS)) + ("data.num_workers=2", "data.pin_memory=true")
M_OVERRIDES = tuple(kaggle_overrides(CACHE, run_dir=RUNS))   # as panocnn-b1-uncertainty resolved M2/M3

if sha256_file(CACHE / "metadata.csv") != METADATA_SHA256:
    raise GateError("panocnn-data-v1 metadata SHA-256 drifted")
_, split_file = resolve_split(S1_SWEEP.cells[0].resolve(OVERRIDES))
if sha256_file(Path(split_file)) != SPLIT_A_SHA256:
    raise GateError("Protocol A split SHA-256 drifted")
print("metadata and Protocol A split verified")

assert wandb.login(key=os.environ["WANDB_API_KEY"], verify=True), "W&B rejected WANDB_API_KEY"
print(f"W&B online | project={S1_SWEEP.cells[0].resolve().logging.project} | group={S1_SWEEP.id}")
timm.create_model("resnext50_32x4d.fb_swsl_ig1b_ft_in1k", pretrained=True, num_classes=0)


def recipe_diff(a, b) -> dict:
    """Flattened differences between two resolved configs."""
    def flat(obj, prefix=""):
        out = {}
        for k, v in (dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj).items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                out.update(flat(v, key + "."))
            else:
                out[key] = v
        return out
    fa, fb = flat(a), flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


ALLOWED_DIFF = {"id", "seed", "logging.group", "logging.name", "logging.run_name"}
for arm in ("CORAL", "DEX"):
    reference = B1_SWEEP.cell(f"B1_{arm}").resolve(OVERRIDES)
    for seed in SEEDS:
        diff = recipe_diff(reference, S1_SWEEP.cell(f"S1_{arm}_seed{seed}").resolve(OVERRIDES))
        extra = set(diff) - ALLOWED_DIFF
        if extra or "seed" not in diff:
            raise GateError(f"S1_{arm}_seed{seed} departs from B1_{arm} beyond the seed: "
                            f"{ {k: diff[k] for k in extra} }")
print("S1 recipes differ from B1_CORAL / B1_DEX in seed and logging only")

# %% Cell 4 -- stage this kernel's previous session (continuation) and state
for cid, source in sorted(discover(mounted_runs_roots()).items()):
    if cid.startswith("S1_") and not (RUNS / cid).exists():
        shutil.copytree(source, RUNS / cid)
        print(f"staged {cid} from {source}")
for found in sorted(Path("/kaggle/input").glob(f"**/s1/preds/*_s{RUN_SEED}_*")):
    if not (PREDS / found.name).exists():
        shutil.copy2(found, PREDS / found.name)
prev_manifest = sorted(Path("/kaggle/input").glob(f"**/s1/manifest_s{RUN_SEED}.json"))
MANIFEST = json.loads(prev_manifest[0].read_text()) if prev_manifest else {"finding": "F0049", "models": {}}
MOUNTED = discover(mounted_runs_roots())


def save_manifest() -> None:
    write_json(OUT / f"manifest_s{RUN_SEED}.json", MANIFEST)


# %% Cell 5 -- helpers: training, inference, export
def remaining_seconds() -> float:
    return SESSION_HOURS * 3600.0 - (time.time() - SESSION_START)


def run_cell_train(cid: str, extra: tuple[str, ...] = ()) -> int | None:
    """Train or resume one S1 cell under 2xT4 DDP, stopping before the session ends."""
    budget = remaining_seconds() - 45 * 60          # keep time for the export and labels
    if budget < 20 * 60:
        print(f"budget low ({remaining_seconds() / 60:.0f} min left); deferring {cid}")
        return None
    command = [sys.executable, "-m", "panocnn", "run-sweep", "--sweep", str(S1_SWEEP_PATH), "--resume",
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


def resolved(sweep, cid: str, cache_root: Path | None = None):
    base = OVERRIDES if sweep is S1_SWEEP else M_OVERRIDES
    if cache_root is not None:
        base = (f"paths.cache_root={cache_root.as_posix()}", "data.num_workers=2")
    return sweep.cell(cid).resolve(tuple(base))


def run_dir_of(model: str, seed: int) -> Path:
    sweep, cid, origin = CELLS[(model, seed)]
    return RUNS / cid if origin == "trained" else MOUNTED[cid]


def infer(model: str, seed: int, rows, cache_root: Path | None = None) -> dict:
    """One deterministic pass of best.pt (code path of panocnn-b1-uncertainty)."""
    sweep, cid, _ = CELLS[(model, seed)]
    cfg = resolved(sweep, cid, cache_root)
    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data,
                              cfg.train.batch_size, shuffle=False)
    net = build_model(cfg.model)
    load_model_weights(net, run_dir_of(model, seed) / "checkpoints" / "best.pt")
    out_rows, chunks = [], []
    for chunk, probs in iter_predictions(net, loader, device=DEVICE):
        out_rows += chunk
        if probs is not None:
            chunks.append(probs.numpy().astype(np.float64))
    probs = np.concatenate(chunks, axis=0)
    centers = np.asarray(cfg.model.bins.centers, dtype=np.float64)
    if centers.shape[0] != probs.shape[1] and hasattr(net, "centers"):
        centers = net.centers.detach().cpu().double().numpy()
    if centers.shape[0] != probs.shape[1]:
        raise GateError(f"{cid}: {probs.shape[1]} probabilities but {centers.shape[0]} bin centres")
    probs = probs / probs.sum(axis=1, keepdims=True)
    del net
    torch.cuda.empty_cache()
    return {"ids": [r.id for r in out_rows], "a_hat": np.array([r.a_hat for r in out_rows]),
            "s": np.array([r.s for r in out_rows]), "sigma": np.array([r.sigma for r in out_rows]),
            "probs": probs, "centers": centers}


def save_pred(model: str, seed: int, subset: str, pred: dict, ages=None) -> Path:
    path = PREDS / f"{model}_s{seed}_{subset}.npz"
    np.savez_compressed(path, ids=np.array(pred["ids"], dtype=np.str_), a_hat=pred["a_hat"], s=pred["s"],
                        sigma=pred["sigma"], probs=pred["probs"].astype(np.float16), centers=pred["centers"],
                        **({} if ages is None else {"age": ages}))
    return path


table, _ = resolve_split(resolved(S1_SWEEP, S1_SWEEP.cells[0].id))
ROWS = {s: [r for r in table.rows if r.subset == s] for s in ("val", "test")}
assert len(ROWS["val"]) == 520 and len(ROWS["test"]) == 521, {k: len(v) for k, v in ROWS.items()}
AGE = {s: {r.id: float(r.age) for r in v} for s, v in ROWS.items()}

# BRAR is staged and cached once, blind (labels are not read until Cell 9)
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


def export(model: str, seed: int) -> None:
    """val/test/BRAR predictions with a reproduction gate on the run's own test table."""
    sweep, cid, origin = CELLS[(model, seed)]
    key = f"{model}_s{seed}"
    if key in MANIFEST["models"] and all((PREDS / f"{key}_{s}.npz").is_file() for s in ("val", "test", "brar")):
        print(f"{key}: already exported")
        return
    run_dir = run_dir_of(model, seed)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = EXPECTED_MOUNTED_HASHES[cid] if origin == "mounted" else config_hash(resolved(sweep, cid))
    if manifest["config_hash"] != expected:
        raise GateError(f"{cid}: config hash {manifest['config_hash'][:12]} is not the expected run")
    if manifest["split"]["split_sha256"] != SPLIT_A_SHA256:
        raise GateError(f"{cid}: trained on another split")
    for subset in ("val", "test"):
        pred = infer(model, seed, ROWS[subset])
        save_pred(model, seed, subset, pred, np.array([AGE[subset][i] for i in pred["ids"]]))
        if subset == "test":
            with (run_dir / "predictions_test.csv").open(encoding="utf-8-sig", newline="") as handle:
                stored = {r["id"]: float(r["a_hat"]) for r in csv.DictReader(handle)}
            gap = max(abs(a - stored[i]) for i, a in zip(pred["ids"], pred["a_hat"], strict=True))
            if gap > REPRODUCTION_LIMIT_YEARS:
                raise GateError(f"{cid}: re-inference differs from the run's test table by {gap:.4f} y")
    brar = infer(model, seed, BRAR_ROWS, cache_root=BRAR_CACHE)
    brar["ids"] = [SOURCE_OF[i] for i in brar["ids"]]
    digest = sha256_bytes(save_pred(model, seed, "brar", brar).read_bytes())
    MANIFEST["models"][key] = {"cell": cid, "origin": origin, "config_hash": manifest["config_hash"],
                               "reproduction_gap_test": float(gap), "brar_blind_sha256": digest}
    save_manifest()
    print(f"{key} ({cid}): exported, test gap {gap:.4f} y", flush=True)


# %% Cell 6 -- export the four mounted DLDL seed models first (checks the export path)
for model in ("M2_dldl_fixed", "M3_dldl_adaptive"):
    for seed in SEEDS:
        cid = CELLS[(model, seed)][1]
        if cid not in MOUNTED or not (MOUNTED[cid] / "checkpoints" / "best.pt").is_file():
            raise GateError(f"{cid}: best.pt is not among the mounted outputs ({sorted(MOUNTED)})")
        export(model, seed)

# %% Cell 7 -- DDP preflight, then train the four S1 cells
S1_IDS = [c.id for c in S1_SWEEP.cells if c.id.endswith(f"_seed{RUN_SEED}")]
assert len(S1_IDS) == 2, S1_IDS
if not MANIFEST.get("preflight_ok"):
    pre = SCRATCH / "preflight"
    for cid in S1_IDS:
        code = run_cell_train(cid, (f"paths.runs_dir={pre.as_posix()}", "train.epochs=1",
                                    "train.limit_batches=4", "logging.wandb=false"))
        if code != 0:
            raise GateError(f"DDP preflight failed for {cid} (exit {code})")
    shutil.rmtree(pre, ignore_errors=True)
    MANIFEST["preflight_ok"] = True
    save_manifest()
    print("2xT4 DDP preflight passed for the four S1 cells", flush=True)

for cid in S1_IDS:
    if b1.finished(RUNS / cid):
        continue
    code = run_cell_train(cid)
    if code is None:
        break
    if code != 0:
        raise RuntimeError(f"{cid}: training failed with exit code {code}")
    if b1.finished(RUNS / cid) and not (RUNS / cid / "predictions_test.csv").is_file():
        run_prediction(resolved(S1_SWEEP, cid), run_dir=RUNS / cid, subset="test", save_distributions=True)

# %% Cell 8 -- export the trained S1 models
for model, arm in (("B1_CORAL", "CORAL"), ("B1_DEX", "DEX")):
    for seed in SEEDS:
        cid = f"S1_{arm}_seed{seed}"
        if b1.finished(RUNS / cid):
            if not (RUNS / cid / "predictions_test.csv").is_file():
                run_prediction(resolved(S1_SWEEP, cid), run_dir=RUNS / cid, subset="test",
                               save_distributions=True)
            export(model, seed)

# %% Cell 9 -- open BRAR labels only when all eight models are exported and frozen
done = sorted(MANIFEST["models"])
all_keys = sorted(f"{m}_s{s}" for (m, s) in CELLS)
if done == all_keys:
    MANIFEST["brar_frozen_sha256"] = sha256_bytes("".join(MANIFEST["models"][k]["brar_blind_sha256"]
                                                          for k in all_keys).encode())
    labels = read_labels(next(BRAR.glob("**/meta_data.csv")))
    for key in all_keys:
        ids = np.load(PREDS / f"{key}_brar.npz")["ids"]
        np.save(PREDS / f"{key}_brar_age.npy", np.array([labels[str(i)]["age"] for i in ids]))
    MANIFEST["labels_opened"] = True
    save_manifest()
    print("BRAR estimates frozen:", MANIFEST["brar_frozen_sha256"])

# %% Cell 10 -- sync W&B, prune optimiser state, hand-off
sync_offline_runs(RUNS)
for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    latest = run_dir / "checkpoints" / "latest.pt"
    if latest.is_file() and b1.finished(run_dir) and (run_dir / "predictions_test.csv").is_file():
        latest.unlink()
shutil.rmtree(SCRATCH, ignore_errors=True)

missing = [k for k in all_keys if k not in MANIFEST["models"]]
next_action = (f"S1 SEED {RUN_SEED} COMPLETE -- download with "
               f"`kaggle kernels output bahiskaraananda/panocnn-s1-dental-seeds-s{RUN_SEED} -p result/nb19/s1`"
               if not missing else f"python experiments/dental_seeds/push_dental_seeds.py --seed {RUN_SEED} --continue")
(WORK / f"S1_CONTINUE_s{RUN_SEED}.txt").write_text(f"Next action: {next_action}\nMissing: {missing}\n", encoding="utf-8")
print(json.dumps({"hours": round((time.time() - SESSION_START) / 3600, 2), "exported": done,
                  "missing": missing, "next": next_action}, indent=2))
