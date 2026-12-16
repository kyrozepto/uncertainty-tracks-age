"""Notebook 17c -- B1 literature benchmark on the external BRAR cohort (F0047 extension).

Consumes : panocnn-repo, panocnn-data-v1, brar-external-kaggle, and two notebook outputs:
           `panocnn-b1-literature-benchmark` (Protocol A runs, 8x best.pt) and
           `panocnn-external-brar` (F0033 frozen M1/M2/M3 BRAR estimates).
Produces : /kaggle/working/b1_brar/  REPORT.md, tables, figures, blind + labeled predictions
Runtime  : GPU T4, roughly 20-30 minutes. No W&B, no training.

Order is the point of this file, as in notebooks9/01_external_brar.py:
  1. gates: every arm has its Protocol A best.pt, config hash and split digest match,
     BRAR images match checksums.csv;
  2. reproduction gate: re-predicting the Protocol A test set reproduces the stored
     predictions_test.csv within 0.05 y for every arm;
  3. blind BRAR inference (placeholder labels), frozen to disk and SHA-256 hashed;
  4. cross-check against the blind estimates the training kernel wrote in Cell 7;
  5. only then is meta_data.csv opened and the analysis run.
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
OUT = WORK / "b1_brar"
SCRATCH = WORK / "_scratch"
for directory in (OUT, SCRATCH):
    directory.mkdir(parents=True, exist_ok=True)

ARMS = ("B1_DANET", "B1_DASNET", "B1_DENSEN", "B1_DENTAGE",
        "B1_INCEPTIONV4", "B1_RESNET_VIT", "B1_CORAL", "B1_DEX")
REFS = ("M1_scalar", "M2_dldl_fixed", "M3_dldl_adaptive")
LABEL = {
    "B1_DANET": "DANet", "B1_DASNET": "DASNet", "B1_DENSEN": "DENSEN (SSR-Net)",
    "B1_DENTAGE": "DentAge", "B1_INCEPTIONV4": "Inception-V4", "B1_RESNET_VIT": "ResNet50-ViT",
    "B1_CORAL": "CORAL", "B1_DEX": "DEX",
    "M1_scalar": "M1 scalar", "M2_dldl_fixed": "M2 DLDL fixed", "M3_dldl_adaptive": "M3 DLDL adaptive",
}
METADATA_SHA256 = "0b467e729a6841c5ce5eee43f9e4873a27b024a413097fa987dbed224da2662a"
SPLIT_A_SHA256 = "759efe29c0d3f5debe663c0f95a47b2a260c0b8c9db97d873f49311ece796984"
REPRODUCTION_LIMIT_YEARS = 0.05
CROSSCHECK_LIMIT_YEARS = 0.05
BOOT_N = 200 if SMOKE else 2000
BOOT_SEED = 20260808
TOLERANCES = (1, 2, 3, 5, 10)
BUCKETS = ((0, 20, "<20"), (20, 30, "20-30"), (30, 40, "30-40"),
           (40, 50, "40-50"), (50, 60, "50-60"), (60, 200, "60+"))
TRAIN_AGE_RANGE = (4.08, 88.16)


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
F0033_OUT = find_input("panocnn-external-brar")
sys.path.insert(0, str(REPO))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")],
               check=True)
for name, path in (("repo", REPO), ("cache", CACHE), ("brar", BRAR), ("b1", B1_OUT), ("f0033", F0033_OUT)):
    print(f"{name:6s}: {path}")

# %% Cell 2 -- imports and gate: every arm is the Protocol A run the benchmark reports
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from panocnn.config import config_hash  # noqa: E402
from panocnn.data.dataset import build_dataloader, build_dataset  # noqa: E402
from panocnn.data.offline import CacheSpec, TargetSize, build_cache  # noqa: E402
from panocnn.data.splits import resolve_split  # noqa: E402
from panocnn.eval.predict import predict  # noqa: E402
from panocnn.exp.external_age import read_labels, sha256_bytes, stage_blind, staged_rows  # noqa: E402
from panocnn.exp.sweep import load_sweep  # noqa: E402
from panocnn.models.model import build_model  # noqa: E402
from panocnn.platform import kaggle_overrides  # noqa: E402
from panocnn.train.checkpoint import load_model_weights  # noqa: E402
from panocnn.utils import sha256_file, write_json  # noqa: E402


class GateError(RuntimeError):
    """The evaluation cannot run exactly as designed."""


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

SWEEP = load_sweep(REPO / "configs/research/b1_literature_benchmark.yaml")
OVERRIDES = tuple(kaggle_overrides(CACHE, run_dir=SCRATCH / "runs")) + ("data.num_workers=2", "data.pin_memory=true")
if sha256_file(CACHE / "metadata.csv") != METADATA_SHA256:
    raise GateError("panocnn-data-v1 metadata SHA-256 drifted")

RUN_DIRS: dict[str, Path] = {}
for cid in ARMS:
    run_dir = B1_OUT / "runs" / cid
    if not (run_dir / "checkpoints" / "best.pt").is_file():
        raise GateError(f"{cid}: best.pt missing under {run_dir}")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = SWEEP.cell(cid).resolve(OVERRIDES)
    if manifest["config_hash"] != config_hash(cfg):
        raise GateError(f"{cid}: config hash {manifest['config_hash'][:12]} != sweep {config_hash(cfg)[:12]}")
    if manifest["split"]["split_sha256"] != SPLIT_A_SHA256:
        raise GateError(f"{cid}: not trained on the Protocol A split")
    RUN_DIRS[cid] = run_dir
    print(f"{cid}: {run_dir} (config {manifest['config_hash'][:12]})")
LOG: dict = {"arms": {c: {"config_hash": json.loads((RUN_DIRS[c] / "manifest.json").read_text())["config_hash"]}
                      for c in ARMS}}


def infer(cid: str, cache_root: Path | None, rows) -> dict[str, float]:
    """One deterministic pass of best.pt over rows; returns id -> a_hat."""
    extra = OVERRIDES if cache_root is None else (f"paths.cache_root={cache_root.as_posix()}", "data.num_workers=2")
    cfg = SWEEP.cell(cid).resolve(tuple(extra))
    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data,
                              cfg.train.batch_size, shuffle=False)
    model = build_model(cfg.model)
    load_model_weights(model, RUN_DIRS[cid] / "checkpoints" / "best.pt")
    preds = predict(model, loader, device=DEVICE)
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {p.id: float(p.a_hat) for p in preds}


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# %% Cell 3 -- gate: this inference path reproduces the Protocol A test predictions
table, split_path = resolve_split(SWEEP.cell(ARMS[0]).resolve(OVERRIDES))
if sha256_file(Path(split_path)) != SPLIT_A_SHA256:
    raise GateError("Protocol A split SHA-256 drifted")
test_rows = [r for r in table.rows if r.subset == "test"]
assert len(test_rows) == 521, len(test_rows)
if SMOKE:
    test_rows = test_rows[:32]

INTERNAL: dict[str, dict[str, tuple[float, float]]] = {}
for cid in ARMS:
    stored = {r["id"]: (float(r["a"]), float(r["a_hat"])) for r in read_csv(RUN_DIRS[cid] / "predictions_test.csv")}
    fresh = infer(cid, None, test_rows)
    gap = max(abs(fresh[i] - stored[i][1]) for i in fresh)
    LOG["arms"][cid]["reproduction_gap"] = gap
    print(f"{cid}: largest gap from stored Protocol A estimates {gap:.4f} y")
    if gap > REPRODUCTION_LIMIT_YEARS:
        raise GateError(f"{cid}: inference path does not reproduce Protocol A (gap {gap:.4f} y)")
    INTERNAL[cid] = stored
for ref in REFS:
    INTERNAL[ref] = {r["id"]: (float(r["a"]), float(r["a_hat"])) for r in read_csv(BRAR / f"internal_{ref}.csv")}

# %% Cell 4 -- stage BRAR blind (placeholder labels) and build the cache with the training builder
expected = {r["file"]: r["sha256"] for r in read_csv(BRAR / "checksums.csv")}
images = sorted(BRAR.glob("**/patient_image_*.jpg"))
if {p.name for p in images} != set(expected):
    raise GateError("mounted BRAR images are not the prepared set")
for path in images:
    if sha256_bytes(path.read_bytes()) != expected[path.name]:
        raise GateError(f"{path.name}: checksum mismatch")
if SMOKE:
    images = images[:24]
mapping = stage_blind(images, SCRATCH / "stage")
brar_cache = SCRATCH / "cache"
build_cache(CacheSpec(source_dirs=(SCRATCH / "stage",), output_dir=brar_cache, targets=(TargetSize(768, 384),)))
staged = staged_rows(mapping)
source_of = {m["id"]: m["source"] for m in mapping}
print(f"BRAR staged blind: {len(mapping)} images")

# %% Cell 5 -- blind estimates, frozen and hashed before any label is read
blind: dict[str, dict[str, float]] = {m["source"]: {} for m in mapping}
for cid in ARMS:
    for rid, a_hat in infer(cid, brar_cache, staged).items():
        blind[source_of[rid]][cid] = a_hat
    print(f"{cid}: BRAR blind estimates done", flush=True)

ref_rows = read_csv(next(F0033_OUT.glob("**/external_brar/predictions_blind.csv")))
for row in ref_rows:
    if row["source"] in blind:
        for ref in REFS:
            blind[row["source"]][ref] = float(row[f"a_hat_{ref}"])
MODELS = ARMS + REFS
missing = [s for s, v in blind.items() if set(v) != set(MODELS)]
if missing:
    raise GateError(f"{len(missing)} images lack an estimate from some model, e.g. {missing[:3]}")

blind_path = OUT / "predictions_blind.csv"
with blind_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["file", *[f"a_hat_{m}" for m in MODELS]])
    for name in sorted(blind):
        writer.writerow([name, *[f"{blind[name][m]:.4f}" for m in MODELS]])
LOG["blind_sha256"] = sha256_bytes(blind_path.read_bytes())
print("estimates frozen:", LOG["blind_sha256"])

# %% Cell 6 -- cross-check against the blind estimates the training kernel wrote (Cell 7 of 01)
prior_dir = B1_OUT / "b1" / "brar_blind"
if (prior_dir / "mapping.csv").is_file():
    prior_src = {r["id"]: r["source"] for r in read_csv(prior_dir / "mapping.csv")}
    for cid in ARMS:
        path = prior_dir / f"predictions_{cid}.csv"
        if not path.is_file():
            continue
        diffs = [abs(float(r["a_hat"]) - blind[prior_src[r["id"]]][cid])
                 for r in read_csv(path) if prior_src.get(r["id"]) in blind]
        LOG["arms"][cid]["crosscheck_gap"] = max(diffs)
        print(f"{cid}: largest gap from training-kernel blind estimates {max(diffs):.4f} y")
        if max(diffs) > CROSSCHECK_LIMIT_YEARS:
            raise GateError(f"{cid}: fresh BRAR estimates differ from training-kernel copy ({max(diffs):.4f} y)")
else:
    print("no training-kernel brar_blind copy mounted; cross-check skipped")

# %% Cell 7 -- open the labels, analyse
labels = read_labels(next(BRAR.glob("**/meta_data.csv")))
names = sorted(blind)
if not set(names) <= set(labels):
    raise GateError(f"{len(set(names) - set(labels))} BRAR images without a label")
age = np.array([labels[n]["age"] for n in names])
level = np.array([int(labels[n]["level"]) for n in names])
est = {m: np.array([blind[n][m] for n in names]) for m in MODELS}
err = {m: est[m] - age for m in MODELS}
ae = {m: np.abs(err[m]) for m in MODELS}
rng = np.random.default_rng(BOOT_SEED)
BOOT = rng.integers(0, len(names), size=(BOOT_N, len(names)))


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values[BOOT].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adjusted = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def internal_mae(m: str) -> float:
    return float(np.mean([abs(a_hat - a) for a, a_hat in INTERNAL[m].values()]))


metrics = []
for m in MODELS:
    lo, hi = ci(ae[m])
    row = {
        "model": m, "label": LABEL[m], "n": len(names),
        "mae": float(ae[m].mean()), "mae_ci_low": lo, "mae_ci_high": hi,
        "rmse": float(np.sqrt((err[m] ** 2).mean())), "bias": float(err[m].mean()),
        "r2": float(1 - (err[m] ** 2).sum() / ((age - age.mean()) ** 2).sum()),
        "internal_mae": internal_mae(m),
    }
    row["mae_shift"] = row["mae"] - row["internal_mae"]
    for t in TOLERANCES:
        row[f"cs@{t}"] = float((ae[m] <= t).mean())
    for lo_age, hi_age, tag in BUCKETS:
        keep = (age >= lo_age) & (age < hi_age)
        row[f"mae_{tag}"] = float(ae[m][keep].mean()) if keep.any() else math.nan
    in_range = (age >= TRAIN_AGE_RANGE[0]) & (age <= TRAIN_AGE_RANGE[1])
    row["mae_in_train_range"] = float(ae[m][in_range].mean())
    metrics.append(row)

comparisons = []
for ref in ("M2_dldl_fixed", "M3_dldl_adaptive"):
    for m in MODELS:
        if m == ref:
            continue
        diff = ae[m] - ae[ref]
        lo, hi = ci(diff)
        comparisons.append({
            "model": m, "reference": ref, "delta_mae": float(diff.mean()),
            "ci_low": lo, "ci_high": hi,
            "wilcoxon_p": float(wilcoxon(ae[m], ae[ref]).pvalue),
            "internal_delta": internal_mae(m) - internal_mae(ref),
        })
adj = holm([c["wilcoxon_p"] for c in comparisons])
for c, p in zip(comparisons, adj, strict=True):
    c["holm_p"] = p

by_level = []
for lv in sorted(set(level.tolist())):
    keep = level == lv
    by_level.append({"level": lv, "n": int(keep.sum()), **{f"mae_{m}": float(ae[m][keep].mean()) for m in MODELS}})

int_maes = [internal_mae(m) for m in MODELS]
ext_maes = [float(ae[m].mean()) for m in MODELS]
rank = spearmanr(int_maes, ext_maes)
lit_rank = spearmanr([internal_mae(m) for m in ARMS], [float(ae[m].mean()) for m in ARMS])
LOG["rank_spearman_all"] = {"rho": float(rank.statistic), "p": float(rank.pvalue)}
LOG["rank_spearman_b1"] = {"rho": float(lit_rank.statistic), "p": float(lit_rank.pvalue)}
LOG["n"] = len(names)
LOG["age_range"] = [float(age.min()), float(age.max())]
LOG["n_outside_train_range"] = int((~((age >= TRAIN_AGE_RANGE[0]) & (age <= TRAIN_AGE_RANGE[1]))).sum())

# %% Cell 8 -- write tables, figures and report
def write_rows(path: Path, rows: list[dict]) -> None:
    header = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


write_rows(OUT / "table_metrics.csv", metrics)
write_rows(OUT / "table_comparisons.csv", comparisons)
write_rows(OUT / "table_by_level.csv", by_level)
with (OUT / "predictions_labeled.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["file", "age", "level", *[f"a_hat_{m}" for m in MODELS]])
    for i, n in enumerate(names):
        writer.writerow([n, f"{age[i]:.2f}", level[i], *[f"{est[m][i]:.4f}" for m in MODELS]])
write_json(OUT / "results.json", {"log": LOG, "metrics": metrics, "comparisons": comparisons, "by_level": by_level})

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

order = sorted(MODELS, key=lambda m: float(ae[m].mean()))
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for y, m in enumerate(order):
    color = "#1f6f8b" if m in REFS else "#8a8a8a"
    ax.plot([internal_mae(m), float(ae[m].mean())], [y, y], color=color, lw=1.2, alpha=0.6)
    ax.scatter(internal_mae(m), y, marker="o", facecolor="white", edgecolor=color, zorder=3)
    ax.scatter(float(ae[m].mean()), y, marker="o", color=color, zorder=3)
ax.set_yticks(range(len(order)), [LABEL[m] for m in order])
ax.invert_yaxis()
ax.set_xlabel("MAE (years)   open = internal Protocol A test, filled = external BRAR")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_internal_vs_external.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
tags = [b[2] for b in BUCKETS]
for m in order:
    vals = [next(r for r in metrics if r["model"] == m)[f"mae_{t}"] for t in tags]
    ax.plot(tags, vals, marker="o", lw=2.0 if m in REFS else 1.0,
            color=None if m in REFS else "#b0b0b0", label=LABEL[m] if m in REFS else None)
ax.set_xlabel("BRAR age band (years)")
ax.set_ylabel("MAE (years)")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_mae_by_age.png", dpi=200)
plt.close(fig)


def f(x: float, d: int = 3) -> str:
    return "nan" if x != x else f"{x:.{d}f}"


lines = [
    "# B1 literature benchmark on external BRAR (F0047 extension)",
    "",
    f"- Cohort: BRAR (figshare 30155974 v3), n = {LOG['n']}, ages {LOG['age_range'][0]:.1f}-{LOG['age_range'][1]:.1f} y, "
    f"{LOG['n_outside_train_range']} outside the training range {TRAIN_AGE_RANGE}",
    "- Models: Protocol A best.pt of 8 B1 arms (fresh inference) + frozen F0033 estimates for M1/M2/M3",
    f"- Reproduction gate (Protocol A test, limit {REPRODUCTION_LIMIT_YEARS} y): max gap "
    f"{max(LOG['arms'][c]['reproduction_gap'] for c in ARMS):.4f} y",
    f"- Cross-check vs training-kernel blind estimates: max gap "
    f"{max((LOG['arms'][c].get('crosscheck_gap', float('nan')) for c in ARMS), default=float('nan')):.4f} y",
    f"- Blind estimates SHA-256 (frozen before labels): `{LOG['blind_sha256']}`",
    f"- Bootstrap: {BOOT_N} paired resamples, seed {BOOT_SEED}; Holm over {len(comparisons)} Wilcoxon tests",
    "",
    "## Accuracy",
    "",
    "| Model | MAE [95% CI] | Internal MAE | Shift | RMSE | Bias | R² | CS@5 | MAE <20 | MAE 50-60 | MAE 60+ |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in sorted(metrics, key=lambda r: r["mae"]):
    lines.append(
        f"| {r['label']} | {f(r['mae'])} [{f(r['mae_ci_low'])}, {f(r['mae_ci_high'])}] | {f(r['internal_mae'])} | "
        f"{r['mae_shift']:+.3f} | {f(r['rmse'])} | {r['bias']:+.3f} | {f(r['r2'], 4)} | {100 * r['cs@5']:.1f} | "
        f"{f(r['mae_<20'], 2)} | {f(r['mae_50-60'], 2)} | {f(r['mae_60+'], 2)} |"
    )
lines += ["", "## Paired comparisons (positive = worse than reference)", "",
          "| Model | Reference | ΔMAE external [95% CI] | ΔMAE internal | Wilcoxon p | Holm p |",
          "|---|---|---|---|---|---|"]
for c in comparisons:
    lines.append(f"| {LABEL[c['model']]} | {LABEL[c['reference']]} | {c['delta_mae']:+.3f} "
                 f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['internal_delta']:+.3f} | "
                 f"{c['wilcoxon_p']:.3g} | {c['holm_p']:.3g} |")
lines += ["", "## Rank stability (internal MAE vs external MAE)", "",
          f"- All 11 models: Spearman rho = {LOG['rank_spearman_all']['rho']:.3f} (p = {LOG['rank_spearman_all']['p']:.3g})",
          f"- 8 B1 arms: Spearman rho = {LOG['rank_spearman_b1']['rho']:.3f} (p = {LOG['rank_spearman_b1']['p']:.3g})",
          "", "## MAE by BRAR level", "",
          "| Level | n | " + " | ".join(LABEL[m] for m in MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]
for r in by_level:
    lines.append(f"| {r['level']} | {r['n']} | " + " | ".join(f(r[f'mae_{m}'], 2) for m in MODELS) + " |")
lines += ["", "Descriptive only: single seed, Protocol A checkpoints, one external cohort.", ""]
report = "\n".join(lines)
(OUT / "REPORT.md").write_text(report, encoding="utf-8")
shutil.rmtree(SCRATCH, ignore_errors=True)
print(report)
print(f"done in {(time.time() - SESSION_START) / 60:.1f} min")
