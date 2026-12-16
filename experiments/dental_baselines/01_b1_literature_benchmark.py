"""Notebook 17 -- B1 Published OPG Forensic Age Estimation Benchmark (F0047).

Sweep    : configs/research/b1_literature_benchmark.yaml
Rules    : panocnn/exp/literature_benchmark.py
Models   : panocnn/models/literature.py + timm (ResNet-50, Inception-V4, ResNeXt-50 SWSL)
Consumes : `panocnn-repo`, `panocnn-data-v1`, optional `brar-external-kaggle`,
           and on continuation sessions the previous output of
           `panocnn-b1-literature-benchmark` (`python experiments/dental_baselines/push_b1.py --continue`).
Produces : /kaggle/working/runs/B1_*/          training runs, predictions, metrics
           /kaggle/working/b1/                 JSON, Markdown & LaTeX comparison tables
           /kaggle/working/B1_CONTINUE.txt     next-session instructions
Runtime  : GPU T4 x2 (effective batch 64 locked). Budget-aware resumable execution stops
           cleanly inside 11.0 h so checkpoints, tables and W&B runs are preserved.

Benchmark Suite (Protocol A hold-out, n=521, seed 42 -- identical to M1/M2/M3):
  Axis 1 -- Published OPG Architectures:
    1. B1_DANET       : Vila-Blanco et al. (IEEE TMI, 2020) -- 5-block sequential CNN
    2. B1_DASNET      : Vila-Blanco et al. (IEEE TMI, 2020) -- Dual-path Age+Sex CNN
    3. B1_DENSEN      : Wang et al. (BMC Bioinformatics, 2022) -- SSR-Net 3-stage CNN
    4. B1_DENTAGE     : Bizjak & Robic (J. Forensic Sci., 2024) -- Pretrained ResNet-50 + L1
    5. B1_INCEPTIONV4 : Oliveira et al. (Scientific Reports, 2024) -- Pretrained Inception-V4 + L1
    6. B1_RESNET_VIT  : Yeom et al. (Scientific Reports, 2023) -- ResNet-50 + 4L ViT Hybrid + L1
  Axis 2 -- Controlled Formulation Comparators (same ResNeXt-50 SWSL backbone):
    7. B1_CORAL       : Cao et al. (PRL, 2020) -- Rank-consistent ordinal regression (K=101)
    8. B1_DEX         : Rothe et al. (IJCV, 2018) -- Hard CE + softmax expectation (K=101)

Needs the WANDB_API_KEY secret (Add-ons -> Secrets); a non-smoke session fails fast in Cell 1
without it so you can enable the secret and click Save & Run All without wasting GPU time.
"""

# %% Cell 1 -- W&B key gate first (stops immediately if secret is not yet attached)
import os
import time

SESSION_START = time.time()
SMOKE = False
SESSION_HOURS = 11.0
OWNER = "bahiskaraananda"

try:
    from kaggle_secrets import UserSecretsClient

    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
except Exception as exc:  # noqa: BLE001
    if not SMOKE:
        raise RuntimeError(
            "attach the WANDB_API_KEY secret (Add-ons -> Secrets), then click Save & Run All"
        ) from exc
    os.environ["WANDB_MODE"] = "offline"
    print(f"W&B key unavailable ({type(exc).__name__}); logging offline.")
print("W&B key present" if os.environ.get("WANDB_API_KEY") else "W&B offline")

# %% Cell 2 -- bootstrap inputs and package dependencies
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def find_input(slug: str, owner: str = OWNER, *, required: bool = True) -> Path | None:
    root = Path("/kaggle/input")
    for candidate in (root / slug, root / owner / slug, root / "datasets" / owner / slug):
        if candidate.is_dir():
            return candidate
    matches = sorted(p for p in root.glob(f"**/{slug}") if p.is_dir())
    if matches:
        return matches[0]
    if not required:
        return None
    mounted = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    raise FileNotFoundError(f"{slug!r} is not mounted. Attached inputs: {mounted or '<none>'}")


REPO = find_input("panocnn-repo")
DATA_ROOT = find_input("panocnn-data-v1")
BRAR = find_input("brar-external-kaggle", required=False)
assert REPO is not None and DATA_ROOT is not None
CACHE = DATA_ROOT / "cache"

sys.path.insert(0, str(REPO))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")],
    check=True,
)
print("repo :", REPO)
print("cache:", CACHE)
print("brar :", BRAR or "<not attached>")

# %% Cell 3 -- hardware, provenance SHA-256 verification & W&B login check
import timm  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402

from panocnn.config import config_hash  # noqa: E402
from panocnn.data.splits import resolve_split  # noqa: E402
from panocnn.eval.metrics import evaluate_rows  # noqa: E402
from panocnn.eval.predict import predict, read_predictions, run_prediction, write_predictions  # noqa: E402
from panocnn.exp import literature_benchmark as b1  # noqa: E402
from panocnn.exp.sweep import load_sweep  # noqa: E402
from panocnn.platform import kaggle_overrides  # noqa: E402
from panocnn.train.tracking import log_held_out_metrics, sync_offline_runs  # noqa: E402
from panocnn.utils import sha256_file, write_json  # noqa: E402

print("timm", timm.__version__, "| torch", torch.__version__)
print(
    f"CUDA devices: {torch.cuda.device_count()}",
    [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
)
assert torch.cuda.device_count() >= 2, "B1 requires T4 x2 (locked effective batch 64)"

WORK = Path("/kaggle/working")
RUNS = WORK / ("smoke_runs" if SMOKE else "runs")
OUT = WORK / ("b1_smoke" if SMOKE else "b1")
SCRATCH = WORK / "_scratch"
for directory in (RUNS, OUT, SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
SWEEP_PATH = REPO / "configs/research/b1_literature_benchmark.yaml"

OVERRIDES = kaggle_overrides(CACHE, run_dir=RUNS) + [
    "data.num_workers=2",
    "data.pin_memory=true",
]
if SMOKE:
    OVERRIDES += ["train.epochs=1", "train.limit_batches=4", "logging.wandb=false"]

SWEEP = load_sweep(SWEEP_PATH)
assert sha256_file(CACHE / "metadata.csv") == METADATA_SHA256, "metadata SHA-256 drifted"
_, split_file = resolve_split(SWEEP.cells[0].resolve(tuple(OVERRIDES)))
assert sha256_file(Path(split_file)) == SPLIT_A_SHA256, "Protocol A split SHA-256 drifted"
print("metadata and Protocol A split verified against canonical thesis digests")

if os.environ.get("WANDB_API_KEY") and not SMOKE:
    assert wandb.login(key=os.environ["WANDB_API_KEY"], verify=True), "W&B rejected WANDB_API_KEY"
    print(f"W&B: online | project={SWEEP.cells[0].resolve().logging.project} | group={SWEEP.id}")

# Pre-download all pretrained timm backbones once before 2xT4 DDP workers start.
for backbone_name in ("resnet50", "inception_v4", "resnext50_32x4d.fb_swsl_ig1b_ft_in1k"):
    timm.create_model(backbone_name, pretrained=True, num_classes=0)
    print(f"cached pretrained weights: {backbone_name}")

# %% Cell 4 -- stage prior session outputs (--continue) and state
from panocnn.exp.staging import discover, mounted_runs_roots  # noqa: E402

if not SMOKE:
    prev_roots = [r for r in mounted_runs_roots() if "panocnn-b1" in str(r)]
    previous = discover(prev_roots)
    for cid, source in sorted(previous.items()):
        if cid.startswith("B1_") and not (RUNS / cid).exists():
            shutil.copytree(source, RUNS / cid)
            print(f"staged {cid} from {source}")
    if not (OUT / "state.json").exists():
        found = sorted(Path("/kaggle/input").glob("**/b1/state.json"))
        if found:
            shutil.copy2(found[0], OUT / "state.json")
            print(f"kept state.json from {found[0]}")

STATE = json.loads((OUT / "state.json").read_text(encoding="utf-8")) if (OUT / "state.json").is_file() else {}


def save_state() -> None:
    write_json(OUT / "state.json", STATE)


def check_identity(run_dir: Path, cfg) -> None:
    manifest = run_dir / "manifest.json"
    if manifest.is_file():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        assert recorded["config_hash"] == config_hash(cfg), f"{run_dir.name}: config_hash mismatch"
        assert recorded["split"]["split_sha256"] == SPLIT_A_SHA256, f"{run_dir.name}: split_sha256 mismatch"


# %% Cell 5 -- training, evaluation & 2xT4 DDP preflight helpers
def remaining_seconds() -> float:
    return SESSION_HOURS * 3600.0 - (time.time() - SESSION_START)


def run_cell_train(sweep_path: Path, cid: str, extra: tuple[str, ...] = ()) -> int | None:
    """Train or resume one cell under 2xT4 DDP, stopping gracefully before session expiry."""
    reserve = 20 * 60 if not SMOKE else 60
    budget = remaining_seconds() - reserve
    if budget < (15 * 60 if not SMOKE else 60):
        print(f"budget low ({remaining_seconds() / 60:.1f} min left); deferring {cid} to next session")
        return None
    command = [
        sys.executable,
        "-m",
        "panocnn",
        "run-sweep",
        "--sweep",
        str(sweep_path),
        "--resume",
        *OVERRIDES,
        *extra,
        "--only",
        cid,
    ]
    print(f"[{(time.time() - SESSION_START) / 3600:.2f} h] training {cid}", flush=True)
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True)
    try:
        return process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print(f"session budget reached during {cid}; sending SIGTERM so checkpoints save cleanly", flush=True)
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return None


def score_cell(sweep, cid: str) -> None:
    """Ensure predictions_test.csv, metrics_test.json, and W&B held-out summary are written."""
    run_dir = RUNS / cid
    cfg = sweep.cell(cid).resolve(tuple(OVERRIDES))
    pred_csv = run_dir / "predictions_test.csv"
    if not pred_csv.is_file():
        arm_key = cid.removeprefix("B1_")
        save_dist = b1.ARMS[arm_key].distributional if arm_key in b1.ARMS else False
        run_prediction(cfg, run_dir=run_dir, subset="test", save_distributions=save_dist)
    metrics_json = run_dir / "metrics_test.json"
    if not metrics_json.is_file():
        rows = read_predictions(pred_csv)
        metrics = evaluate_rows(rows, cfg.eval)
        write_json(metrics_json, metrics)
        if not SMOKE:
            log_held_out_metrics(cfg, run_dir=run_dir, metrics=metrics, subset="test")


def run_ddp_preflight() -> None:
    """Run 4 batches of all 8 literature models through real 2xT4 DDP before investing GPU hours."""
    if STATE.get("preflight_ok") or SMOKE:
        return
    pre_dir = SCRATCH / "preflight"
    for cell in (c for c in SWEEP.cells if c.id in RUN_CELLS):
        extra = (
            f"paths.runs_dir={pre_dir.as_posix()}",
            "train.epochs=1",
            "train.limit_batches=4",
            "logging.wandb=false",
        )
        code = run_cell_train(SWEEP_PATH, cell.id, extra)
        assert code == 0, f"DDP preflight failed for {cell.id} (exit={code})"
    shutil.rmtree(pre_dir, ignore_errors=True)
    STATE["preflight_ok"] = True
    save_state()
    print(f"2xT4 DDP preflight passed for all {len(SWEEP.cells)} literature models", flush=True)


# %% Cell 6 -- preflight + train & evaluate all 8 literature models
# Session v6 errored on a transient Kaggle secrets ConnectionError and replaced the kernel
# output, so the 7 finished arms cannot be staged here. They are kept locally in
# result/nb17/main/runs; this session trains B1_DEX alone and the report is merged locally.
RUN_CELLS = ("B1_DEX",)
cell_ids = [c.id for c in SWEEP.cells if c.id in RUN_CELLS]
run_ddp_preflight()
all_done = True
for cid in cell_ids:
    cfg = SWEEP.cell(cid).resolve(tuple(OVERRIDES))
    check_identity(RUNS / cid, cfg)
    if not b1.finished(RUNS / cid):
        code = run_cell_train(SWEEP_PATH, cid)
        if code is None:
            all_done = False
            break
        if code != 0:
            raise RuntimeError(f"{cid}: training failed with exit code {code}")
        if not b1.finished(RUNS / cid):
            all_done = False
            break
    score_cell(SWEEP, cid)

    # Publish incremental W&B comparison table after every completed arm!
    payload = b1.build_benchmark_report(
        RUNS,
        subset="test",
        bootstrap_n=100 if SMOKE else 1000,
    )
    paths = b1.write_report(payload, OUT, stem="b1_report")
    b1.log_report_to_wandb(
        payload,
        paths,
        run_dir=OUT / "wandb_summary",
        project="panocnn-exp",
        group="B1_literature_benchmark",
        enabled=not SMOKE,
    )

final_payload = b1.build_benchmark_report(
    RUNS,
    subset="test",
    bootstrap_n=100 if SMOKE else 1000,
)
final_paths = b1.write_report(final_payload, OUT, stem="b1_report")
print(final_paths["markdown"].read_text(encoding="utf-8"))

# %% Cell 7 -- optional blind external BRAR inference for completed models
if BRAR is not None and remaining_seconds() > (20 * 60 if not SMOKE else 60):
    from panocnn.data.dataset import build_dataloader, build_dataset  # noqa: E402
    from panocnn.data.offline import CacheSpec, TargetSize, build_cache  # noqa: E402
    from panocnn.exp.external_age import sha256_bytes, stage_blind, staged_rows  # noqa: E402
    from panocnn.models.model import build_model  # noqa: E402
    from panocnn.train.checkpoint import load_model_weights  # noqa: E402

    brar_out = OUT / "brar_blind"
    brar_out.mkdir(parents=True, exist_ok=True)
    with (BRAR / "checksums.csv").open(encoding="utf-8", newline="") as handle:
        checksums = {r["file"]: r["sha256"] for r in csv.DictReader(handle)}
    images = sorted(BRAR.glob("**/patient_image_*.jpg"))
    assert {p.name for p in images} == set(checksums), "BRAR image set differs from checksums.csv"
    for path in images:
        assert sha256_bytes(path.read_bytes()) == checksums[path.name], f"{path.name}: checksum mismatch"
    if SMOKE:
        images = images[:16]
    mapping = stage_blind(images, SCRATCH / "brar_stage")
    brar_cache = SCRATCH / "brar_cache"
    build_cache(
        CacheSpec(
            source_dirs=(SCRATCH / "brar_stage",),
            output_dir=brar_cache,
            targets=(TargetSize(768, 384),),
        )
    )
    brar_rows = staged_rows(mapping)
    with (brar_out / "mapping.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "source"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(mapping)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for cell in SWEEP.cells:
        cid = cell.id
        if not b1.finished(RUNS / cid):
            continue
        target = brar_out / f"predictions_{cid}.csv"
        if target.is_file():
            continue
        cfg_brar = cell.resolve((f"paths.cache_root={brar_cache.as_posix()}",))
        ds = build_dataset(cfg_brar, brar_rows, train=False)
        dl = build_dataloader(ds, cfg_brar.data, cfg_brar.train.batch_size, shuffle=False)
        model = build_model(cfg_brar.model)
        load_model_weights(model, RUNS / cid / "checkpoints" / "best.pt")
        preds = predict(model, dl, device=device)
        write_predictions(target, preds)
        del model
        torch.cuda.empty_cache()
        print(f"BRAR blind predictions written: {target.name}", flush=True)

# %% Cell 8 -- prune finished optimizer states, sync offline W&B, write hand-off
if not SMOKE:
    sync_offline_runs(RUNS)
    sync_offline_runs(OUT / "wandb_summary")

freed_bytes = 0
for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    latest = run_dir / "checkpoints" / "latest.pt"
    if latest.is_file() and b1.finished(run_dir) and (run_dir / "predictions_test.csv").is_file():
        freed_bytes += latest.stat().st_size
        latest.unlink()
        print(f"pruned {latest}")
print(f"reclaimed {freed_bytes / 1e9:.2f} GB from finished latest.pt checkpoints")

shutil.rmtree(SCRATCH, ignore_errors=True)

unfinished = [
    c for c in cell_ids if not (b1.finished(RUNS / c) and (RUNS / c / "predictions_test.csv").is_file())
]
next_cmd = "ALL B1 PROTOCOL A ARMS COMPLETE" if not unfinished else "python experiments/dental_baselines/push_b1.py --continue"
session_summary = {
    "finding": "F0047",
    "smoke": SMOKE,
    "hours_elapsed": round((time.time() - SESSION_START) / 3600.0, 3),
    "completed": len(cell_ids) - len(unfinished),
    "total": len(cell_ids),
    "unfinished": unfinished,
    "next_action": next_cmd,
}
write_json(OUT / "b1_session.json", session_summary)
(WORK / "B1_CONTINUE.txt").write_text(
    f"Next action: {next_cmd}\nUnfinished: {unfinished}\n",
    encoding="utf-8",
)
print(json.dumps(session_summary, indent=2))
if SMOKE:
    assert not unfinished, f"smoke left cells unfinished: {unfinished}"
    print("B1 SMOKE PASSED")
