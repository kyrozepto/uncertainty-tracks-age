"""Notebook 17d -- uncertainty comparison: DLDL vs CORAL vs DEX (F0047 extension).

Question : on the identical ResNeXt-50 SWSL backbone, CORAL and DEX tie DLDL on MAE. Do their
           predicted age distributions carry the same quality of per-case uncertainty?
Models   : distributional -- M2_dldl_fixed, M3_dldl_adaptive, B1_CORAL, B1_DEX
           point anchors  -- M1_scalar, B1_INCEPTIONV4 (conformal residual intervals only)
Subsets  : Protocol A val (n~520, conformal calibration), Protocol A test (n=521),
           external BRAR (n=988, blind inference, labels opened after the estimates are frozen)
Consumes : panocnn-repo, panocnn-data-v1, brar-external-kaggle, and notebook outputs
           panocnn-b1-literature-benchmark (B1 best.pt), panocnn-nb2-train01-m1-scalar-m2-dldl-fixed
           and panocnn-nb2-train02-m3-dldl-adaptive (M1/M2/M3 best.pt).
Produces : /kaggle/working/b1_unc/  REPORT.md, tables, figures, per-case predictions + distributions
Runtime  : GPU T4, roughly 30-45 minutes. No W&B, no training.

Metrics (all descriptive; single seed; Protocol A checkpoints):
  raw distribution : NLL (continuous density, bins as uniform intervals), CRPS, central-interval
                     coverage / width / Winkler score at 80/90/95%, calibration error over 19 central
                     levels, PIT KS distance, Spearman(|error|, spread), AURC of selective prediction
  split conformal  : calibrated on val at alpha = 0.10 and 0.05 -- absolute residual (all models),
                     residual / spread (distributional), residual / sigma (M3), CQR on the predicted
                     quantiles (distributional); coverage, width, worst-decade coverage on test and BRAR
  paired bootstrap : NLL, CRPS and conformal width differences against M3 with 95% CIs
"""

# %% Cell 1 -- settings and bootstrap
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

SESSION_START = time.time()
OWNER = "bahiskaraananda"
SMOKE = False
WORK = Path("/kaggle/working")
OUT = WORK / "b1_unc"
SCRATCH = WORK / "_scratch"
for directory in (OUT, OUT / "preds", SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

DIST = ("M3_dldl_adaptive", "M2_dldl_fixed", "B1_CORAL", "B1_DEX")
POINT = ("M1_scalar", "B1_INCEPTIONV4")
MODELS = DIST + POINT
B1_MODELS = tuple(m for m in MODELS if m.startswith("B1_"))
M_MODELS = tuple(m for m in MODELS if m.startswith("M"))
REF = "M3_dldl_adaptive"
LABEL = {"M1_scalar": "M1 scalar", "M2_dldl_fixed": "M2 DLDL fixed", "M3_dldl_adaptive": "M3 DLDL adaptive",
         "B1_CORAL": "CORAL", "B1_DEX": "DEX", "B1_INCEPTIONV4": "Inception-V4"}
METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
REPRODUCTION_LIMIT_YEARS = 0.05
ALPHAS = (0.10, 0.05)
RAW_LEVELS = (0.80, 0.90, 0.95)
CAL_LEVELS = tuple(round(x, 2) for x in [0.05 * k for k in range(1, 20)])
BOOT_N = 200 if SMOKE else 2000
BOOT_SEED = 20260808
BUCKETS = ((0, 20, "<20"), (20, 30, "20-30"), (30, 40, "30-40"),
           (40, 50, "40-50"), (50, 60, "50-60"), (60, 200, "60+"))
MIN_BUCKET_N = 20


def find_input(slug: str) -> Path:
    root = Path("/kaggle/input")
    for candidate in (root / slug, root / OWNER / slug, root / "datasets" / OWNER / slug,
                      root / "notebooks" / OWNER / slug):
        if candidate.is_dir():
            return candidate
    matches = sorted(p for p in root.glob(f"**/{slug}") if p.is_dir())
    if matches:
        return matches[0]
    raise FileNotFoundError(f"{slug!r} is not mounted. Attached: {sorted(p.name for p in root.iterdir())}")


REPO = find_input("panocnn-repo")
CACHE = find_input("panocnn-data-v1") / "cache"
BRAR = find_input("brar-external-kaggle")
B1_OUT = find_input("panocnn-b1-literature-benchmark")
sys.path.insert(0, str(REPO))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")],
               check=True)
for name, path in (("repo", REPO), ("cache", CACHE), ("brar", BRAR), ("b1", B1_OUT)):
    print(f"{name:6s}: {path}")

# %% Cell 2 -- imports and gate: every checkpoint is the run the thesis / benchmark reports
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from panocnn.exp.staging import discover, mounted_runs_roots  # noqa: E402
from panocnn.config import config_hash  # noqa: E402
from panocnn.data.dataset import build_dataloader, build_dataset  # noqa: E402
from panocnn.data.offline import CacheSpec, TargetSize, build_cache  # noqa: E402
from panocnn.data.splits import resolve_split  # noqa: E402
from panocnn.eval.predict import iter_predictions  # noqa: E402
from panocnn.exp.external_age import (  # noqa: E402
    EXPECTED_CONFIG_HASHES, read_labels, sha256_bytes, stage_blind, staged_rows,
)
from panocnn.exp.sweep import load_sweep  # noqa: E402
from panocnn.models.model import build_model  # noqa: E402
from panocnn.platform import kaggle_overrides  # noqa: E402
from panocnn.train.checkpoint import load_model_weights  # noqa: E402
from panocnn.utils import sha256_file, write_json  # noqa: E402


class GateError(RuntimeError):
    """The evaluation cannot run exactly as designed."""


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
if sha256_file(CACHE / "metadata.csv") != METADATA_SHA256:
    raise GateError("panocnn-data-v1 metadata SHA-256 drifted")

B1_SWEEP = load_sweep(REPO / "configs/research/b1_literature_benchmark.yaml")
M_SWEEP = load_sweep(REPO / "configs/sweeps/layer1_main.yaml")
B1_OVR = tuple(kaggle_overrides(CACHE, run_dir=SCRATCH / "runs")) + ("data.num_workers=2", "data.pin_memory=true")
M_OVR = tuple(kaggle_overrides(CACHE, run_dir=SCRATCH / "runs"))


def cell_of(model: str):
    return (B1_SWEEP if model.startswith("B1_") else M_SWEEP).cell(model)


def resolved(model: str, cache_root: Path | None = None):
    base = B1_OVR if model.startswith("B1_") else M_OVR
    if cache_root is not None:
        base = (f"paths.cache_root={cache_root.as_posix()}", "data.num_workers=2")
    return cell_of(model).resolve(tuple(base))


mounted = discover(mounted_runs_roots())
RUN_DIRS: dict[str, Path] = {}
LOG: dict = {"models": {}}
for model in MODELS:
    run_dir = B1_OUT / "runs" / model if model.startswith("B1_") else mounted.get(model)
    if run_dir is None or not (run_dir / "checkpoints" / "best.pt").is_file():
        raise GateError(f"{model}: best.pt not found among mounted outputs ({sorted(mounted)})")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = config_hash(resolved(model)) if model.startswith("B1_") else EXPECTED_CONFIG_HASHES[model]
    if manifest["config_hash"] != expected:
        raise GateError(f"{model}: config hash {manifest['config_hash'][:12]} is not the reported run")
    RUN_DIRS[model] = run_dir
    LOG["models"][model] = {"run_dir": str(run_dir), "config_hash": manifest["config_hash"]}
    print(f"{model}: {run_dir} ({manifest['config_hash'][:12]})")


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def infer(model: str, rows, cache_root: Path | None = None) -> dict:
    """One deterministic pass of best.pt; ids, estimates, spread, sigma, full distribution."""
    cfg = resolved(model, cache_root)
    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data,
                              cfg.train.batch_size, shuffle=False)
    net = build_model(cfg.model)
    load_model_weights(net, RUN_DIRS[model] / "checkpoints" / "best.pt")
    out_rows, chunks = [], []
    for chunk, probs in iter_predictions(net, loader, device=DEVICE):
        out_rows += chunk
        if probs is not None:
            chunks.append(probs.numpy().astype(np.float64))
    centers = None
    probs = None
    if chunks:
        probs = np.concatenate(chunks, axis=0)
        centers = np.asarray(cfg.model.bins.centers, dtype=np.float64)
        if centers.shape[0] != probs.shape[1] and hasattr(net, "centers"):
            centers = net.centers.detach().cpu().double().numpy()
        if centers.shape[0] != probs.shape[1]:
            raise GateError(f"{model}: {probs.shape[1]} probabilities but {centers.shape[0]} bin centers")
        probs = probs / probs.sum(axis=1, keepdims=True)
    del net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {
        "ids": [r.id for r in out_rows],
        "a_hat": np.array([r.a_hat for r in out_rows]),
        "s": np.array([r.s for r in out_rows]),
        "sigma": np.array([r.sigma for r in out_rows]),
        "probs": probs, "centers": centers,
    }


def save_pred(model: str, subset: str, pred: dict, ages: np.ndarray | None) -> Path:
    path = OUT / "preds" / f"{model}_{subset}.npz"
    extra = {} if pred["probs"] is None else {"probs": pred["probs"].astype(np.float16), "centers": pred["centers"]}
    np.savez_compressed(path, ids=np.array(pred["ids"], dtype=np.str_), a_hat=pred["a_hat"], s=pred["s"],
                        sigma=pred["sigma"], **({} if ages is None else {"age": ages}), **extra)
    return path


# %% Cell 3 -- Protocol A val + test inference, reproduction gate on test
table, split_path = resolve_split(resolved(B1_MODELS[0]))
if sha256_file(Path(split_path)) != SPLIT_A_SHA256:
    raise GateError("Protocol A split SHA-256 drifted")
rows_by = {s: [r for r in table.rows if r.subset == s] for s in ("val", "test")}
assert len(rows_by["test"]) == 521, len(rows_by["test"])
if SMOKE:
    rows_by = {s: v[:48] for s, v in rows_by.items()}
age_by = {s: {r.id: float(r.age) for r in v} for s, v in rows_by.items()}

PRED: dict[str, dict[str, dict]] = {m: {} for m in MODELS}
for model in MODELS:
    for subset in ("val", "test"):
        pred = infer(model, rows_by[subset])
        pred["age"] = np.array([age_by[subset][i] for i in pred["ids"]])
        PRED[model][subset] = pred
        save_pred(model, subset, pred, pred["age"])
    stored_path = (RUN_DIRS[model] / "predictions_test.csv" if model.startswith("B1_")
                   else BRAR / f"internal_{model}.csv")
    stored = {r["id"]: float(r["a_hat"]) for r in read_csv(stored_path)}
    test = PRED[model]["test"]
    gap = max(abs(a - stored[i]) for i, a in zip(test["ids"], test["a_hat"], strict=True))
    LOG["models"][model]["reproduction_gap"] = float(gap)
    print(f"{model}: val/test inferred, largest gap from reported test estimates {gap:.4f} y", flush=True)
    if gap > REPRODUCTION_LIMIT_YEARS:
        raise GateError(f"{model}: inference path does not reproduce the reported test estimates ({gap:.4f} y)")

# %% Cell 4 -- BRAR blind inference, frozen and hashed before labels are read
expected_sha = {r["file"]: r["sha256"] for r in read_csv(BRAR / "checksums.csv")}
images = sorted(BRAR.glob("**/patient_image_*.jpg"))
if {p.name for p in images} != set(expected_sha):
    raise GateError("mounted BRAR images are not the prepared set")
for path in images:
    if sha256_bytes(path.read_bytes()) != expected_sha[path.name]:
        raise GateError(f"{path.name}: checksum mismatch")
if SMOKE:
    images = images[:48]
mapping = stage_blind(images, SCRATCH / "stage")
brar_cache = SCRATCH / "cache"
build_cache(CacheSpec(source_dirs=(SCRATCH / "stage",), output_dir=brar_cache, targets=(TargetSize(768, 384),)))
staged = staged_rows(mapping)
source_of = {m["id"]: m["source"] for m in mapping}
digest = []
for model in MODELS:
    pred = infer(model, staged, cache_root=brar_cache)
    pred["ids"] = [source_of[i] for i in pred["ids"]]
    PRED[model]["brar"] = pred
    digest.append(sha256_bytes(save_pred(model, "brar", pred, None).read_bytes()))
    print(f"{model}: BRAR blind inferred", flush=True)
LOG["brar_blind_sha256"] = sha256_bytes("".join(digest).encode())
print("BRAR estimates frozen:", LOG["brar_blind_sha256"])

# Cross-check point estimates with the frozen F0033 / B1 external tables when mounted.
f0033 = sorted(Path("/kaggle/input").glob("**/external_brar/predictions_blind.csv"))
if f0033:
    ref_rows = {r["source"]: r for r in read_csv(f0033[0])}
    for model in M_MODELS:
        pred = PRED[model]["brar"]
        gap = max(abs(a - float(ref_rows[i][f"a_hat_{model}"])) for i, a in zip(pred["ids"], pred["a_hat"], strict=True)
                  if i in ref_rows)
        LOG["models"][model]["brar_crosscheck_gap"] = float(gap)
        print(f"{model}: largest gap from F0033 BRAR estimates {gap:.4f} y")

# %% Cell 5 -- open BRAR labels
labels = read_labels(next(BRAR.glob("**/meta_data.csv")))
for model in MODELS:
    pred = PRED[model]["brar"]
    missing = [i for i in pred["ids"] if i not in labels]
    if missing:
        raise GateError(f"{len(missing)} BRAR images without a label")
    pred["age"] = np.array([labels[i]["age"] for i in pred["ids"]])
    np.save(OUT / "preds" / f"{model}_brar_age.npy", pred["age"])


# %% Cell 6 -- distribution and conformal helpers
def edges_cdf(probs: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bins as uniform intervals around their centres: edge grid and CDF at the edges (n, K+1)."""
    step = float(np.median(np.diff(centers)))
    edges = np.concatenate([centers - step / 2, [centers[-1] + step / 2]])
    cdf = np.concatenate([np.zeros((probs.shape[0], 1)), np.cumsum(probs, axis=1)], axis=1)
    cdf[:, -1] = 1.0
    return edges, cdf


def quantiles(probs: np.ndarray, centers: np.ndarray, q: float) -> np.ndarray:
    edges, cdf = edges_cdf(probs, centers)
    return np.array([np.interp(q, cdf[i], edges) for i in range(len(probs))])


def pit(probs: np.ndarray, centers: np.ndarray, y: np.ndarray) -> np.ndarray:
    edges, cdf = edges_cdf(probs, centers)
    return np.array([np.interp(y[i], edges, cdf[i]) for i in range(len(probs))])


def nll(probs: np.ndarray, centers: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Negative log density of the true age under the piecewise-uniform density (per case)."""
    step = float(np.median(np.diff(centers)))
    idx = np.clip(np.floor((y - (centers[0] - step / 2)) / step).astype(int), 0, len(centers) - 1)
    density = probs[np.arange(len(y)), idx] / step
    return -np.log(np.maximum(density, 1e-8))


def crps(probs: np.ndarray, centers: np.ndarray, y: np.ndarray, refine: int = 4) -> np.ndarray:
    """CRPS = integral (F(x) - 1[x >= y])^2 dx with the piecewise-linear CDF, per case."""
    edges, cdf = edges_cdf(probs, centers)
    grid = np.linspace(edges[0], edges[-1], (len(edges) - 1) * refine + 1)
    dx = grid[1] - grid[0]
    out = np.empty(len(y))
    for i in range(len(y)):
        f = np.interp(grid, edges, cdf[i])
        h = (grid >= y[i]).astype(float)
        out[i] = np.sum((f - h) ** 2) * dx
    return out


def aurc(abs_err: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Selective prediction: reject highest-score cases first. Returns (AURC, MAE of most-confident 50%)."""
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(abs_err[order]) / np.arange(1, len(order) + 1)
    return float(cum.mean()), float(cum[len(order) // 2 - 1])


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def bucket_of(age: np.ndarray) -> np.ndarray:
    out = np.empty(len(age), dtype=object)
    for lo, hi, tag in BUCKETS:
        out[(age >= lo) & (age < hi)] = tag
    return out


rng = np.random.default_rng(BOOT_SEED)
BOOTS: dict[int, np.ndarray] = {}


def paired_ci(diff: np.ndarray) -> tuple[float, float]:
    n = len(diff)
    if n not in BOOTS:
        BOOTS[n] = rng.integers(0, n, size=(BOOT_N, n))
    lo, hi = np.percentile(diff[BOOTS[n]].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


# %% Cell 7 -- raw distribution quality on test and BRAR
PER_CASE: dict[tuple[str, str], dict[str, np.ndarray]] = {}
raw_rows, cal_rows = [], []
for subset in ("test", "brar"):
    for model in MODELS:
        p = PRED[model][subset]
        y, err = p["age"], p["a_hat"] - p["age"]
        row = {"subset": subset, "model": model, "label": LABEL[model], "n": len(y),
               "mae": float(np.abs(err).mean()), "bias": float(err.mean())}
        if p["probs"] is not None:
            probs, centers = p["probs"], p["centers"]
            case_nll, case_crps = nll(probs, centers, y), crps(probs, centers, y)
            PER_CASE[(model, subset)] = {"nll": case_nll, "crps": case_crps}
            u = pit(probs, centers, y)
            row.update({
                "mean_spread": float(np.nanmean(p["s"])), "median_spread": float(np.nanmedian(p["s"])),
                "nll": float(case_nll.mean()), "crps": float(case_crps.mean()),
                "pit_ks": float(np.max(np.abs(np.sort(u) - (np.arange(1, len(u) + 1) - 0.5) / len(u)))),
                "spearman_err_spread": float(spearmanr(np.abs(err), p["s"]).statistic),
            })
            row["aurc"], row["mae_conf50"] = aurc(np.abs(err), p["s"])
            ece = []
            for level in CAL_LEVELS:
                lo_q, hi_q = quantiles(probs, centers, (1 - level) / 2), quantiles(probs, centers, (1 + level) / 2)
                cov = float(((y >= lo_q) & (y <= hi_q)).mean())
                ece.append(abs(cov - level))
                cal_rows.append({"subset": subset, "model": model, "level": level, "coverage": cov,
                                 "mean_width": float((hi_q - lo_q).mean())})
                if level in RAW_LEVELS:
                    a = 1 - level
                    winkler = (hi_q - lo_q) + (2 / a) * ((lo_q - y) * (y < lo_q) + (y - hi_q) * (y > hi_q))
                    tag = int(round(level * 100))
                    row[f"raw{tag}_coverage"] = cov
                    row[f"raw{tag}_width"] = float((hi_q - lo_q).mean())
                    row[f"raw{tag}_winkler"] = float(winkler.mean())
            row["calibration_error"] = float(np.mean(ece))
        if model == "M3_dldl_adaptive":
            row["spearman_err_sigma"] = float(spearmanr(np.abs(err), p["sigma"]).statistic)
        raw_rows.append(row)

# %% Cell 8 -- split conformal calibrated on Protocol A val
def interval_methods(model: str) -> list[str]:
    methods = ["abs"]
    if model in DIST:
        methods += ["norm_spread", "cqr"]
    if model == "M3_dldl_adaptive":
        methods += ["norm_sigma"]
    return methods


def build_interval(model: str, method: str, subset: str, alpha: float, q: float | None = None):
    p = PRED[model][subset]
    y, mu = p["age"], p["a_hat"]
    if method == "abs":
        lo0, hi0, scale = mu, mu, np.ones_like(mu)
    elif method == "norm_spread":
        lo0, hi0, scale = mu, mu, np.maximum(p["s"], 1e-3)
    elif method == "norm_sigma":
        lo0, hi0, scale = mu, mu, np.maximum(p["sigma"], 1e-3)
    else:  # cqr
        lo0 = quantiles(p["probs"], p["centers"], alpha / 2)
        hi0 = quantiles(p["probs"], p["centers"], 1 - alpha / 2)
        scale = np.ones_like(mu)
    scores = np.maximum((lo0 - y) / scale, (y - hi0) / scale)
    if q is None:
        q = conformal_q(scores, alpha)
    return lo0 - q * scale, hi0 + q * scale, q


conf_rows, conf_bucket_rows = [], []
WIDTH: dict[tuple, np.ndarray] = {}
for alpha in ALPHAS:
    for model in MODELS:
        for method in interval_methods(model):
            _, _, q = build_interval(model, method, "val", alpha)
            for subset in ("test", "brar"):
                p = PRED[model][subset]
                lo, hi, _ = build_interval(model, method, subset, alpha, q)
                y = p["age"]
                cover = (y >= lo) & (y <= hi)
                width = hi - lo
                WIDTH[(model, method, subset, alpha)] = width
                buckets = bucket_of(y)
                per_bucket = []
                for _, _, tag in BUCKETS:
                    keep = buckets == tag
                    if keep.sum() >= MIN_BUCKET_N:
                        cov_b = float(cover[keep].mean())
                        per_bucket.append(cov_b)
                        conf_bucket_rows.append({"subset": subset, "alpha": alpha, "model": model, "method": method,
                                                 "bucket": tag, "n": int(keep.sum()), "coverage": cov_b,
                                                 "mean_width": float(width[keep].mean())})
                conf_rows.append({
                    "subset": subset, "alpha": alpha, "model": model, "label": LABEL[model], "method": method,
                    "q": q, "coverage": float(cover.mean()), "mean_width": float(width.mean()),
                    "median_width": float(np.median(width)),
                    "worst_bucket_coverage": min(per_bucket) if per_bucket else math.nan,
                    "max_bucket_gap": max(abs(c - (1 - alpha)) for c in per_bucket) if per_bucket else math.nan,
                    "spearman_width_err": (float(spearmanr(width, np.abs(p["a_hat"] - y)).statistic)
                                           if method != "abs" and np.ptp(width) > 1e-6 else math.nan),
                })

# %% Cell 9 -- paired comparisons against M3
cmp_rows = []
for subset in ("test", "brar"):
    for model in DIST:
        if model == REF:
            continue
        for metric in ("nll", "crps"):
            diff = PER_CASE[(model, subset)][metric] - PER_CASE[(REF, subset)][metric]
            lo, hi = paired_ci(diff)
            cmp_rows.append({"subset": subset, "model": model, "metric": metric, "alpha": "",
                             "delta": float(diff.mean()), "ci_low": lo, "ci_high": hi})
    for alpha in ALPHAS:
        best_ref = min(("norm_spread", "norm_sigma", "cqr", "abs"),
                       key=lambda m: next(r["mean_width"] for r in conf_rows
                                          if r["subset"] == "test" and r["alpha"] == alpha
                                          and r["model"] == REF and r["method"] == m))
        for model in MODELS:
            if model == REF:
                continue
            for method in interval_methods(model):
                diff = WIDTH[(model, method, subset, alpha)] - WIDTH[(REF, best_ref, subset, alpha)]
                lo, hi = paired_ci(diff)
                cmp_rows.append({"subset": subset, "model": model, "metric": f"width_{method}_vs_M3_{best_ref}",
                                 "alpha": alpha, "delta": float(diff.mean()), "ci_low": lo, "ci_high": hi})


# %% Cell 10 -- write tables, figures and report
def write_rows(path: Path, rows: list[dict]) -> None:
    header = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


write_rows(OUT / "table_raw.csv", raw_rows)
write_rows(OUT / "table_calibration_curve.csv", cal_rows)
write_rows(OUT / "table_conformal.csv", conf_rows)
write_rows(OUT / "table_conformal_by_age.csv", conf_bucket_rows)
write_rows(OUT / "table_paired.csv", cmp_rows)
write_json(OUT / "results.json", {"log": LOG, "raw": raw_rows, "conformal": conf_rows, "paired": cmp_rows})

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, subset in zip(axes, ("test", "brar"), strict=True):
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
    for model in DIST:
        pts = [r for r in cal_rows if r["subset"] == subset and r["model"] == model]
        ax.plot([r["level"] for r in pts], [r["coverage"] for r in pts], marker="o", ms=3, label=LABEL[model])
    ax.set_title("Protocol A test" if subset == "test" else "External BRAR")
    ax.set_xlabel("nominal central-interval level")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("empirical coverage (raw predicted distribution)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_calibration.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, subset in zip(axes, ("test", "brar"), strict=True):
    for model in DIST:
        p = PRED[model][subset]
        err = np.abs(p["a_hat"] - p["age"])
        order = np.argsort(p["s"], kind="stable")
        cum = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        ax.plot(np.arange(1, len(order) + 1) / len(order), cum, label=LABEL[model])
    ax.set_title("Protocol A test" if subset == "test" else "External BRAR")
    ax.set_xlabel("fraction retained (lowest predicted spread first)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("MAE of retained cases (years)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_selective.png", dpi=200)
plt.close(fig)


def f(x, d: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


lines = [
    "# Uncertainty comparison: DLDL vs CORAL vs DEX (F0047 extension)",
    "",
    "- Distributional: M2, M3 (201 bins, 0.5 y), CORAL, DEX (101 bins, 1 y). NLL uses the piecewise-uniform",
    "  density, so values are comparable across bin grids. Point anchors: M1, Inception-V4.",
    f"- Reproduction gate (Protocol A test, limit {REPRODUCTION_LIMIT_YEARS} y): max gap "
    f"{max(v['reproduction_gap'] for v in LOG['models'].values()):.4f} y",
    f"- BRAR blind estimates frozen before labels: `{LOG['brar_blind_sha256']}`",
    f"- Conformal calibration: Protocol A val, n = {len(PRED[REF]['val']['age'])}; bootstrap {BOOT_N}, seed {BOOT_SEED}",
    "",
]
for subset, title in (("test", "Protocol A test (n=521)"), ("brar", "External BRAR (n=988)")):
    lines += [f"## Raw predicted distribution -- {title}", "",
              "| Model | MAE | mean spread | NLL | CRPS | 90% cov | 90% width | 90% Winkler | cal. error | PIT KS | ρ(|e|, s) | AURC | MAE conf-50% |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in [r for r in raw_rows if r["subset"] == subset and r["model"] in DIST]:
        lines.append(f"| {r['label']} | {f(r['mae'])} | {f(r['mean_spread'], 2)} | {f(r['nll'])} | {f(r['crps'])} | "
                     f"{100 * r['raw90_coverage']:.1f} | {f(r['raw90_width'], 2)} | {f(r['raw90_winkler'], 2)} | "
                     f"{f(r['calibration_error'])} | {f(r['pit_ks'])} | {f(r['spearman_err_spread'])} | "
                     f"{f(r['aurc'])} | {f(r['mae_conf50'])} |")
    m3 = next(r for r in raw_rows if r["subset"] == subset and r["model"] == REF)
    lines += ["", f"M3 ρ(|e|, σ) = {f(m3.get('spearman_err_sigma'))}", ""]
for alpha in ALPHAS:
    lines += [f"## Split conformal, target {100 * (1 - alpha):.0f}% (calibrated on val)", "",
              "| Model | Method | Test cov | Test width | Test worst-decade cov | BRAR cov | BRAR width | BRAR worst-decade cov | ρ(width, |e|) BRAR |",
              "|---|---|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for method in interval_methods(model):
            t = next(r for r in conf_rows if r["subset"] == "test" and r["alpha"] == alpha
                     and r["model"] == model and r["method"] == method)
            b = next(r for r in conf_rows if r["subset"] == "brar" and r["alpha"] == alpha
                     and r["model"] == model and r["method"] == method)
            lines.append(f"| {LABEL[model]} | {method} | {100 * t['coverage']:.1f} | {f(t['mean_width'], 2)} | "
                         f"{100 * t['worst_bucket_coverage']:.1f} | {100 * b['coverage']:.1f} | {f(b['mean_width'], 2)} | "
                         f"{100 * b['worst_bucket_coverage']:.1f} | {f(b['spearman_width_err'])} |")
    lines.append("")
lines += ["## Paired differences vs M3 (positive = larger than M3; lower is better for all)", "",
          "| Subset | Model | Metric | α | Δ [95% CI] |", "|---|---|---|---|---|"]
for r in cmp_rows:
    lines.append(f"| {r['subset']} | {LABEL[r['model']]} | {r['metric']} | {r['alpha']} | "
                 f"{r['delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] |")
lines += ["", "Descriptive only: single seed, Protocol A checkpoints. Decade coverage uses buckets with n >= "
          f"{MIN_BUCKET_N}.", ""]
report = "\n".join(lines)
(OUT / "REPORT.md").write_text(report, encoding="utf-8")
shutil.rmtree(SCRATCH, ignore_errors=True)
print(report)
print(f"done in {(time.time() - SESSION_START) / 60:.1f} min")
