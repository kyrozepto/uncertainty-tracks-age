"""Notebook 21 -- F0090 dental end-to-end heteroscedastic Laplace NLL baseline (GPU T4 x2).

Question : does a head whose width is *trained* as a likelihood scale, jointly with the age and with
           no stop-gradient, still produce an uncertainty that mostly tracks predicted age, and does
           adding its age-adjusted residual to the age scale narrow the 90% split-conformal interval?
Arm      : H1_LAPLACE_seed{42,1337,2718} in configs/research/f0090_laplace_nll.yaml -- the B1_CORAL /
           B1_DEX recipe (ResNeXt-50 SWSL, 3-layer 512 MLP, AdamW, 80 epochs, patience 20, effective
           batch 64, val-MAE checkpoint) with model.literature.kind = laplace_nll: loss ln b + |e| / b.
Feature  : s = sqrt(2) b, the predicted Laplace SD, exported in the S1 prediction format.
Order    : (1) DDP preflight. (2) train this kernel's seed. (3) export val/test/BRAR with a
           reproduction gate. (4) BRAR labels are opened only after this seed's BRAR estimates are
           frozen and hashed.
Consumes : panocnn-repo, panocnn-data-v1, brar-external-kaggle; on continuation, this kernel's own
           previous output.
Produces : /kaggle/working/runs/H1_LAPLACE_seed{seed}/        training run (W&B panocnn-exp, group F0090_laplace_nll)
           /kaggle/working/f0090/preds/H1_LAPLACE_s{seed}_{val,test,brar}.npz, _brar_age.npy
           /kaggle/working/f0090/manifest_s{seed}.json
           /kaggle/working/F0090_CONTINUE_s{seed}.txt
Split    : one kernel per seed (RUN_SEED below, set by push_laplace_nll.py --seed), so the three
           seeds can run at once.
Runtime  : about 1.7 h per fit on T4 x2 plus about 15 min of export.

W&B is optional: with no WANDB_API_KEY secret the fits run with logging.wandb=false.
"""

# %% Cell 1 -- W&B key gate first (stops immediately if the secret is not attached)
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
except Exception:  # noqa: BLE001 -- W&B is optional for F0090; training logs stay in the run folder
    os.environ["WANDB_MODE"] = "disabled"
print("W&B", "on" if USE_WANDB else "off (no WANDB_API_KEY secret)")

# %% Cell 2 -- inputs and package dependencies
import csv  # noqa: E402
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
    """The run cannot proceed exactly as registered in F0090."""


print("timm", timm.__version__, "| torch", torch.__version__)
assert torch.cuda.device_count() >= 2, "F0090 requires T4 x2 (effective batch 64, as in F0047)"
DEVICE = "cuda"

WORK = Path("/kaggle/working")
RUNS = WORK / "runs"
OUT = WORK / "f0090"
PREDS = OUT / "preds"
SCRATCH = WORK / "_scratch"
for directory in (RUNS, OUT, PREDS, SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
REPRODUCTION_LIMIT_YEARS = 0.05
RUN_SEED = 42                        # replaced by push_laplace_nll.py --seed
assert RUN_SEED in (42, 1337, 2718), RUN_SEED
MODEL = "H1_LAPLACE"
CID = f"H1_LAPLACE_seed{RUN_SEED}"
KEY = f"{MODEL}_s{RUN_SEED}"

SWEEP_PATH = REPO / "configs/research/f0090_laplace_nll.yaml"
SWEEP = load_sweep(SWEEP_PATH)
OVERRIDES = tuple(kaggle_overrides(CACHE, run_dir=RUNS)) + ("data.num_workers=2", "data.pin_memory=true") \
    + (() if USE_WANDB else ("logging.wandb=false",))

if sha256_file(CACHE / "metadata.csv") != METADATA_SHA256:
    raise GateError("panocnn-data-v1 metadata SHA-256 drifted")
_, split_file = resolve_split(SWEEP.cell(CID).resolve(OVERRIDES))
if sha256_file(Path(split_file)) != SPLIT_A_SHA256:
    raise GateError("Protocol A split SHA-256 drifted")
print("metadata and Protocol A split verified")
if SWEEP.cell(CID).resolve(OVERRIDES).model.literature.kind != "laplace_nll":
    raise GateError(f"{CID} does not resolve to the laplace_nll head")

if USE_WANDB:
    assert wandb.login(key=os.environ["WANDB_API_KEY"], verify=True), "W&B rejected WANDB_API_KEY"
    print(f"W&B online | project={SWEEP.cell(CID).resolve().logging.project} | group={SWEEP.id}")
timm.create_model("resnext50_32x4d.fb_swsl_ig1b_ft_in1k", pretrained=True, num_classes=0)

# %% Cell 4 -- stage this kernel's previous session (continuation) and state
for cid, source in sorted(discover(mounted_runs_roots()).items()):
    if cid == CID and not (RUNS / cid).exists():
        shutil.copytree(source, RUNS / cid)
        print(f"staged {cid} from {source}")
for found in sorted(Path("/kaggle/input").glob(f"**/f0090/preds/{KEY}_*")):
    if not (PREDS / found.name).exists():
        shutil.copy2(found, PREDS / found.name)
prev_manifest = sorted(Path("/kaggle/input").glob(f"**/f0090/manifest_s{RUN_SEED}.json"))
MANIFEST = json.loads(prev_manifest[0].read_text()) if prev_manifest else {"finding": "F0090", "models": {}}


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


def resolved(cache_root: Path | None = None):
    base = OVERRIDES
    if cache_root is not None:
        base = (f"paths.cache_root={cache_root.as_posix()}", "data.num_workers=2")
    return SWEEP.cell(CID).resolve(tuple(base))


def infer(rows, cache_root: Path | None = None) -> dict:
    """One deterministic pass of best.pt (code path of panocnn-b1-uncertainty)."""
    cfg = resolved(cache_root)
    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data,
                              cfg.train.batch_size, shuffle=False)
    net = build_model(cfg.model)
    load_model_weights(net, RUNS / CID / "checkpoints" / "best.pt")
    out_rows, chunks = [], []
    for chunk, probs in iter_predictions(net, loader, device=DEVICE):
        out_rows += chunk
        chunks.append(probs.numpy().astype(np.float64))
    probs = np.concatenate(chunks, axis=0)
    centers = net.head.centers.detach().cpu().double().numpy()
    if centers.shape[0] != probs.shape[1]:
        raise GateError(f"{CID}: {probs.shape[1]} probabilities but {centers.shape[0]} bin centres")
    del net
    torch.cuda.empty_cache()
    s = np.array([r.s for r in out_rows], dtype=float)
    if not np.all(np.isfinite(s)) or s.min() <= 0:
        raise GateError(f"{CID}: non-positive or non-finite Laplace SD")
    return {"ids": [r.id for r in out_rows], "a_hat": np.array([r.a_hat for r in out_rows]),
            "s": s, "sigma": np.full(len(s), np.nan), "probs": probs, "centers": centers}


def save_pred(subset: str, pred: dict, ages=None) -> Path:
    path = PREDS / f"{KEY}_{subset}.npz"
    np.savez_compressed(path, ids=np.array(pred["ids"], dtype=np.str_), a_hat=pred["a_hat"], s=pred["s"],
                        sigma=pred["sigma"], probs=pred["probs"].astype(np.float16), centers=pred["centers"],
                        **({} if ages is None else {"age": ages}))
    return path


table, _ = resolve_split(resolved())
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


def export() -> None:
    """val/test/BRAR predictions with a reproduction gate on the run's own test table."""
    if KEY in MANIFEST["models"] and all((PREDS / f"{KEY}_{s}.npz").is_file() for s in ("val", "test", "brar")):
        print(f"{KEY}: already exported")
        return
    run_dir = RUNS / CID
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config_hash"] != config_hash(resolved()):
        raise GateError(f"{CID}: config hash {manifest['config_hash'][:12]} is not the expected run")
    if manifest["split"]["split_sha256"] != SPLIT_A_SHA256:
        raise GateError(f"{CID}: trained on another split")
    gap = float("nan")
    for subset in ("val", "test"):
        pred = infer(ROWS[subset])
        save_pred(subset, pred, np.array([AGE[subset][i] for i in pred["ids"]]))
        if subset == "test":
            with (run_dir / "predictions_test.csv").open(encoding="utf-8-sig", newline="") as handle:
                stored = {r["id"]: float(r["a_hat"]) for r in csv.DictReader(handle)}
            gap = max(abs(a - stored[i]) for i, a in zip(pred["ids"], pred["a_hat"], strict=True))
            if gap > REPRODUCTION_LIMIT_YEARS:
                raise GateError(f"{CID}: re-inference differs from the run's test table by {gap:.4f} y")
    brar = infer(BRAR_ROWS, cache_root=BRAR_CACHE)
    brar["ids"] = [SOURCE_OF[i] for i in brar["ids"]]
    digest = sha256_bytes(save_pred("brar", brar).read_bytes())
    MANIFEST["models"][KEY] = {"cell": CID, "origin": "trained", "config_hash": manifest["config_hash"],
                               "reproduction_gap_test": float(gap), "brar_blind_sha256": digest}
    save_manifest()
    print(f"{KEY} ({CID}): exported, test gap {gap:.4f} y", flush=True)


# %% Cell 6 -- DDP preflight, then train this seed
if not MANIFEST.get("preflight_ok"):
    pre = SCRATCH / "preflight"
    code = run_cell_train(CID, (f"paths.runs_dir={pre.as_posix()}", "train.epochs=1",
                                "train.limit_batches=4", "logging.wandb=false"))
    if code != 0:
        raise GateError(f"DDP preflight failed for {CID} (exit {code})")
    shutil.rmtree(pre, ignore_errors=True)
    MANIFEST["preflight_ok"] = True
    save_manifest()
    print("2xT4 DDP preflight passed", flush=True)

if not b1.finished(RUNS / CID):
    code = run_cell_train(CID)
    if code not in (None, 0):
        raise RuntimeError(f"{CID}: training failed with exit code {code}")

# %% Cell 7 -- export
if b1.finished(RUNS / CID):
    if not (RUNS / CID / "predictions_test.csv").is_file():
        run_prediction(resolved(), run_dir=RUNS / CID, subset="test", save_distributions=True)
    export()

# %% Cell 8 -- open BRAR labels only when this seed's estimates are exported and frozen
if KEY in MANIFEST["models"] and not MANIFEST.get("labels_opened"):
    MANIFEST["brar_frozen_sha256"] = MANIFEST["models"][KEY]["brar_blind_sha256"]
    labels = read_labels(next(BRAR.glob("**/meta_data.csv")))
    ids = np.load(PREDS / f"{KEY}_brar.npz")["ids"]
    np.save(PREDS / f"{KEY}_brar_age.npy", np.array([labels[str(i)]["age"] for i in ids]))
    MANIFEST["labels_opened"] = True
    save_manifest()
    print("BRAR estimates frozen:", MANIFEST["brar_frozen_sha256"])

# %% Cell 9 -- sync W&B, prune optimiser state, hand-off
if USE_WANDB:
    sync_offline_runs(RUNS)
for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    latest = run_dir / "checkpoints" / "latest.pt"
    if latest.is_file() and b1.finished(run_dir) and (run_dir / "predictions_test.csv").is_file():
        latest.unlink()
shutil.rmtree(SCRATCH, ignore_errors=True)

done = KEY in MANIFEST["models"] and MANIFEST.get("labels_opened", False)
slug = f"panocnn-f0090-laplace-nll-s{RUN_SEED}"
next_action = (f"F0090 SEED {RUN_SEED} COMPLETE -- download with "
               f"`kaggle kernels output {OWNER}/{slug} -p result/nb21/f0090`"
               if done else f"python experiments/laplace_e2e/push_laplace_nll.py --seed {RUN_SEED} --continue")
(WORK / f"F0090_CONTINUE_s{RUN_SEED}.txt").write_text(f"Next action: {next_action}\n", encoding="utf-8")
print(json.dumps({"hours": round((time.time() - SESSION_START) / 3600, 2), "done": done,
                  "next": next_action}, indent=2))
