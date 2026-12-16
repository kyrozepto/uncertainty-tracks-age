"""External age evaluation of the three main models on the BRAR cohort.

Answers one revision from the thesis defence: do the two distributional models keep
their advantage over the scalar anchor on radiographs from outside the study
population, and how many estimates are right and how many are wrong?

The rules are registered in ``experiments/findings/F0033-external-brar.md``. The
runner is ``notebooks9/01_external_brar.py``. Three properties matter here.

* Preprocessing is the offline cache builder itself. ``hf-space`` skips the final
  JPEG step of that builder, which moved estimates by 0.20 to 0.48 y in the
  preflight, more than the difference under test.
* Estimates are made blind. Images are staged under placeholder labels, and the age
  table is opened only after the estimates are on disk.
* Nothing is tuned on the cohort: no calibration, no threshold, no choice of model.

Report text is Indonesian because it goes into the thesis. Its prose carries no
semicolons, matching the manuscript's rule. Numeric intervals keep the [a; b] form of
Bab IV.
"""

from __future__ import annotations

import csv
import hashlib
import math
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..config import EvalConfig
from ..data.splits import SplitRow
from ..eval.metrics import bucket_label, in_bucket, point_metrics
from ..eval.report import SIGNIFICANCE_WHITELIST, Comparison, compare
from ..eval.stats import bootstrap_ci, bootstrap_indexed_ci, correlation_pair, paired_bootstrap

__all__ = [
    "MODELS",
    "LABELS",
    "PAIRS",
    "PRIMARY_TOLERANCE",
    "EXPECTED_CONFIG_HASHES",
    "ExternalError",
    "Cohort",
    "stage_blind",
    "staged_rows",
    "read_labels",
    "assemble",
    "wilson",
    "mcnemar_exact",
    "holm",
    "dhash",
    "overlap_candidates",
    "reproduction_gap",
    "reweighted_expectation",
    "analyse",
    "render_report",
    "draw_figures",
    "sha256_bytes",
]

MODELS = ("M1_scalar", "M2_dldl_fixed", "M3_dldl_adaptive")
LABELS = {
    "M1_scalar": "S1 regresi skalar",
    "M2_dldl_fixed": "S2 DLDL lebar tetap",
    "M3_dldl_adaptive": "S3 DLDL lebar adaptif",
}
SHORT = {"M1_scalar": "S1", "M2_dldl_fixed": "S2", "M3_dldl_adaptive": "S3"}
# Colours follow situs.config.CELL_COLOUR. The teal is one step more saturated so
# the three pass the chroma floor of the palette check.
COLOURS = {"M1_scalar": "#b45309", "M2_dldl_fixed": "#2d6cdf", "M3_dldl_adaptive": "#00897b"}

# Test first, baseline second. The first two are SIGNIFICANCE_WHITELIST, so only they
# can carry a verdict and an interval. The third is what the revision asks about for
# S3, and it stays descriptive.
PAIRS = (
    ("M2_dldl_fixed", "M1_scalar"),
    ("M3_dldl_adaptive", "M2_dldl_fixed"),
    ("M3_dldl_adaptive", "M1_scalar"),
)

# "Benar" means an absolute error of at most this many years. Fixed before any
# label was opened.
PRIMARY_TOLERANCE = 5.0
TOLERANCES = (1.0, 2.0, 3.0, 5.0, 10.0)
MIN_GROUP = 30
COVERAGE_Z = 1.96
# BRAR records whole years. If those are floored, the true age sits about this far
# above the recorded one on average.
FLOOR_OFFSET = 0.5
REWEIGHT_EDGES = (18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 76)
REPRODUCTION_LIMIT_YEARS = 0.05

# From result/runs/<cell>/manifest.json. A different hash means different weights.
EXPECTED_CONFIG_HASHES = {
    "M1_scalar": "fc7aacfdfc9b5e685d6b0a8cef88b26a75f11438dc181cb8892c865999d8e2a4",
    "M2_dldl_fixed": "42a9714f98d78c498ef1ecdc5440eeada52ee1780ad1844d254a6a4216e59659",
    "M3_dldl_adaptive": "c9bd9c183408d61c7a3aac2e799bb7d9e43f044b65bd943b2af1bb580f42330c",
}


class ExternalError(RuntimeError):
    """Raised when the evaluation cannot be run exactly as registered."""


@dataclass(frozen=True, slots=True)
class Cohort:
    """One row per radiograph, with every model's estimate aligned."""

    names: tuple[str, ...]
    age: np.ndarray
    level: np.ndarray
    missing_teeth: np.ndarray
    implant: np.ndarray
    scanner: np.ndarray
    estimate: Mapping[str, np.ndarray]
    spread: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.names)

    def error(self, model: str) -> np.ndarray:
        """Signed error, estimate minus age. Positive means overestimated."""
        return self.estimate[model] - self.age

    def absolute(self, model: str) -> np.ndarray:
        return np.abs(self.error(model))

    def take(self, keep: np.ndarray) -> Cohort:
        return Cohort(
            names=tuple(n for n, k in zip(self.names, keep, strict=True) if k),
            age=self.age[keep], level=self.level[keep],
            missing_teeth=self.missing_teeth[keep], implant=self.implant[keep],
            scanner=self.scanner[keep],
            estimate={m: v[keep] for m, v in self.estimate.items()},
            spread={m: v[keep] for m, v in self.spread.items()},
        )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------
# Blind staging
# --------------------------------------------------------------------------


def stage_blind(images: Sequence[Path], stage_dir: Path) -> list[dict[str, str]]:
    """Link images under the builder's filename pattern, with placeholder labels.

    The builder parses sex and age out of a filename. Every image gets ``P`` and
    ``1.00``, so no estimate can depend on a label, and the labels file need not
    exist yet. Neither placeholder reaches the model: it takes the image alone.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(Path(p) for p in images)
    if not ordered:
        raise ExternalError("no images to stage")
    mapping = []
    for number, source in enumerate(ordered, start=1):
        link = stage_dir / f"2000_{number:06d}_P_1.00.jpg"
        try:
            link.symlink_to(source)
        except OSError:  # Windows without the privilege, for the local dry run
            shutil.copy2(source, link)
        mapping.append({"id": f"{number:05d}", "source": source.name})
    return mapping


def staged_rows(mapping: Sequence[Mapping[str, str]]) -> list[SplitRow]:
    """Rows that point ``AgeDataset`` at the staged cache."""
    return [SplitRow(id=m["id"], subset="test", fold=-1, sex="F", age=1.00, stratum="")
            for m in mapping]


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------


def read_labels(path: Path) -> dict[str, dict[str, float]]:
    """Patient-level table keyed by filename. A malformed value is an error."""
    labels: dict[str, dict[str, float]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["File name"]
            if name in labels:
                raise ExternalError(f"duplicate label row for {name}")
            age = float(row["Age"])
            if not 0.0 < age < 120.0:
                raise ExternalError(f"{name}: implausible age {age}")
            labels[name] = {
                "age": age,
                "level": float(row["Level"]),
                "missing_teeth": float(row["Number of missing teeth"]),
                "implant": float(row["Implant"]),
            }
    return labels


def assemble(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, float]]) -> Cohort:
    """Join estimates and labels, requiring the same set of images on both sides."""
    names = tuple(str(r["source"]) for r in rows)
    if len(set(names)) != len(names):
        raise ExternalError("the same image was estimated twice")
    if set(names) != set(labels):
        raise ExternalError(
            f"estimates and labels disagree: {len(set(names) - set(labels))} without a label, "
            f"{len(set(labels) - set(names))} without an estimate"
        )
    column = lambda key: np.asarray([labels[n][key] for n in names], dtype=float)  # noqa: E731
    estimate = {m: np.asarray([float(r[f"a_hat_{m}"]) for r in rows]) for m in MODELS}
    spread = {m: np.asarray([float(r[f"s_{m}"]) for r in rows]) for m in MODELS[1:]}
    for model, values in estimate.items():
        if not np.isfinite(values).all():
            raise ExternalError(f"{model}: non-finite estimate")
    return Cohort(
        names=names, age=column("age"), level=column("level").astype(int),
        missing_teeth=column("missing_teeth"), implant=column("implant"),
        scanner=np.asarray([str(r["scanner"]) for r in rows]),
        estimate=estimate, spread=spread,
    )


# --------------------------------------------------------------------------
# Small statistics
# --------------------------------------------------------------------------


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a proportion."""
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(correct_test: np.ndarray, correct_baseline: np.ndarray) -> dict[str, float]:
    """Exact two-sided McNemar on the discordant pairs.

    Only cases where exactly one model is right carry information about which of
    the two gets more cases right.
    """
    test_only = int(np.sum(correct_test & ~correct_baseline))
    baseline_only = int(np.sum(correct_baseline & ~correct_test))
    discordant = test_only + baseline_only
    if discordant == 0:
        return {"test_only": 0, "baseline_only": 0, "p": 1.0}
    tail = sum(math.comb(discordant, k) for k in range(min(test_only, baseline_only) + 1))
    p = min(1.0, 2.0 * tail / 2.0**discordant)
    return {"test_only": test_only, "baseline_only": baseline_only, "p": p}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment, returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash. ``gray`` is uint8, any size."""
    import cv2

    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def overlap_candidates(
    external: Sequence[int], internal: Sequence[int], *, max_bits: int = 8
) -> list[tuple[int, int, int]]:
    """Pairs ``(external index, internal index, bit distance)`` under the limit."""
    a = np.asarray(external, dtype=np.uint64)
    b = np.asarray(internal, dtype=np.uint64)
    out: list[tuple[int, int, int]] = []
    for i, value in enumerate(a):
        distance = np.array([bin(int(x)).count("1") for x in np.bitwise_xor(b, value)])
        for j in np.flatnonzero(distance <= max_bits):
            out.append((i, int(j), int(distance[j])))
    return out


def reproduction_gap(stored: Mapping[str, float], fresh: Mapping[str, float]) -> float:
    """Largest difference from the estimates the thesis reports, in years."""
    if set(stored) != set(fresh):
        raise ExternalError("the reproduction covers different images than the stored table")
    return max(abs(stored[k] - fresh[k]) for k in stored)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def _model_metrics(c: Cohort, model: str, cfg: EvalConfig) -> dict[str, Any]:
    age, estimate = c.age, c.estimate[model]
    point = point_metrics(age.tolist(), estimate.tolist(), tolerances=TOLERANCES)
    absolute = c.absolute(model)
    signed = c.error(model)

    def rmse(indices: Iterable[int]) -> float:
        i = np.fromiter(indices, dtype=int)
        return float(np.sqrt(np.mean((estimate[i] - age[i]) ** 2)))

    def r2(indices: Iterable[int]) -> float:
        i = np.fromiter(indices, dtype=int)
        total = float(np.sum((age[i] - age[i].mean()) ** 2))
        return 1.0 - float(np.sum((estimate[i] - age[i]) ** 2)) / total if total else math.nan

    options = {"n_resamples": cfg.bootstrap_n, "level": cfg.ci_level, "seed": cfg.bootstrap_seed}
    mae_ci = bootstrap_ci(absolute.tolist(), **options)
    rmse_ci = bootstrap_indexed_ci(len(c), rmse, **options)
    r2_ci = bootstrap_indexed_ci(len(c), r2, **options)
    slope = float(np.polyfit(age, signed, 1)[0]) if len(c) > 1 else math.nan
    return {
        "model": model, "n": len(c),
        "mae": mae_ci.estimate, "mae_low": mae_ci.low, "mae_high": mae_ci.high,
        "rmse": rmse_ci.estimate, "rmse_low": rmse_ci.low, "rmse_high": rmse_ci.high,
        "r2": r2_ci.estimate, "r2_low": r2_ci.low, "r2_high": r2_ci.high,
        "signed": point.signed_error, "error_sd": float(signed.std(ddof=1)),
        "slope_per_year": slope,
    }


def _correct_rows(c: Cohort) -> list[dict[str, Any]]:
    rows = []
    for tolerance in TOLERANCES:
        for model in MODELS:
            right = int(np.sum(c.absolute(model) <= tolerance))
            low, high = wilson(right, len(c))
            rows.append({
                "model": model, "tolerance": tolerance, "benar": right,
                "salah": len(c) - right, "rate": right / len(c), "low": low, "high": high,
                "primary": tolerance == PRIMARY_TOLERANCE,
            })
    return rows


def _discordance(c: Cohort, tolerance: float) -> list[dict[str, Any]]:
    rows = []
    for test, baseline in PAIRS:
        result = mcnemar_exact(c.absolute(test) <= tolerance, c.absolute(baseline) <= tolerance)
        rows.append({"test": test, "baseline": baseline, "tolerance": tolerance, **result})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows


def _comparison_row(c: Cohort, test: str, baseline: str, cfg: EvalConfig) -> dict[str, Any]:
    outcome: Comparison = compare(
        test, baseline, c.absolute(test).tolist(), c.absolute(baseline).tolist(), cfg
    )
    paired_sd = float(np.std(c.absolute(test) - c.absolute(baseline), ddof=1))
    row: dict[str, Any] = {
        "test": test, "baseline": baseline, "n": len(c), "delta": outcome.delta_mae,
        "paired_sd": paired_sd, "detectable": 2.8 * paired_sd / math.sqrt(len(c)),
        "mode": outcome.mode, "reading": str(outcome.reading),
    }
    if outcome.mode == "inferential":
        assert outcome.ci is not None
        row.update(low=outcome.ci.low, high=outcome.ci.high, wilcoxon_p=outcome.wilcoxon_p,
                   verdict=str(outcome.verdict), tests_agree=outcome.tests_agree,
                   excludes_zero=outcome.ci.excludes_zero)
    return row


def _group_rows(c: Cohort, labels: np.ndarray, order: Sequence[str], factor: str,
                cfg: EvalConfig) -> list[dict[str, Any]]:
    """One row per group. Exploratory, so an interval but never a verdict."""
    rows = []
    for group in order:
        keep = labels == group
        n = int(keep.sum())
        if n == 0:
            continue
        sub = c.take(keep)
        row: dict[str, Any] = {"factor": factor, "group": group, "n": n, "small": n < MIN_GROUP,
                               "mean_age": float(sub.age.mean())}
        for model in MODELS:
            short = SHORT[model]
            row[f"mae_{short}"] = float(sub.absolute(model).mean())
            row[f"signed_{short}"] = float(sub.error(model).mean())
            row[f"benar_{short}"] = int(np.sum(sub.absolute(model) <= PRIMARY_TOLERANCE))
        for test, baseline in PAIRS:
            name = f"{SHORT[test]}_{SHORT[baseline]}"
            if (test, baseline) in SIGNIFICANCE_WHITELIST:
                ci = paired_bootstrap(sub.absolute(test).tolist(), sub.absolute(baseline).tolist(),
                                      n_resamples=cfg.bootstrap_n, level=cfg.ci_level,
                                      seed=cfg.bootstrap_seed)
                row.update({f"delta_{name}": ci.estimate, f"low_{name}": ci.low,
                            f"high_{name}": ci.high})
            else:
                row[f"delta_{name}"] = float(sub.absolute(test).mean() - sub.absolute(baseline).mean())
        rows.append(row)
    return rows


def _bucket_labels(age: np.ndarray, cfg: EvalConfig) -> tuple[np.ndarray, list[str]]:
    order = [bucket_label(low, high) for low, high in cfg.buckets]
    labels = []
    for value in age:
        labels.append(next(bucket_label(low, high) for low, high in cfg.buckets
                           if in_bucket(float(value), low, high)))
    return np.asarray(labels), order


def _standardised_by_level(c: Cohort, buckets: np.ndarray, order: Sequence[str]) -> list[dict[str, Any]]:
    """MAE per level, weighted to the whole cohort's age mix.

    Severity and age are tied in this cohort: level 1 is about 14 years younger than
    levels 2 and 3, and error grows with age. Without this a level difference is
    mostly an age difference.
    """
    weight = {b: float(np.mean(buckets == b)) for b in order}
    rows = []
    for level in sorted(set(c.level.tolist())):
        row: dict[str, Any] = {"level": int(level), "n": int(np.sum(c.level == level))}
        for model in MODELS:
            total = covered = signed = 0.0
            for bucket in order:
                keep = (c.level == level) & (buckets == bucket)
                if keep.sum() == 0:
                    continue
                total += weight[bucket] * float(c.absolute(model)[keep].mean())
                signed += weight[bucket] * float(c.error(model)[keep].mean())
                covered += weight[bucket]
            row[f"mae_{SHORT[model]}"] = total / covered
            row[f"signed_{SHORT[model]}"] = signed / covered
            row["weight_covered"] = covered
        rows.append(row)
    return rows


def _uncertainty(c: Cohort, buckets: np.ndarray, order: Sequence[str]) -> list[dict[str, Any]]:
    """Coverage of the Bab IV interval, estimate +/- 1.96 s, and whether s tracks error."""
    rows = []
    for model in MODELS[1:]:
        s = c.spread[model]
        inside = c.absolute(model) <= COVERAGE_Z * s
        link = correlation_pair(s.tolist(), c.absolute(model).tolist())
        row: dict[str, Any] = {
            "model": model, "coverage": float(inside.mean()), "nominal": 0.95,
            "mean_s": float(s.mean()), "pearson": link.pearson, "spearman": link.spearman,
        }
        for bucket in order:
            keep = buckets == bucket
            row[f"coverage_{bucket}"] = float(inside[keep].mean()) if keep.any() else math.nan
        rows.append(row)
    return rows


def reweighted_expectation(
    internal: Mapping[str, Mapping[str, tuple[float, float]]], external_age: np.ndarray
) -> list[dict[str, Any]]:
    """Internal test MAE re-weighted to the cohort's age mix.

    Answers what the cohort's MAE would be if age mix were the only thing that
    changed. The gap to the observed MAE is then a reading of domain shift, not of
    the older population. ``internal`` is model -> id -> (age, estimate).
    """
    edges = np.asarray(REWEIGHT_EDGES, dtype=float)
    counts, _ = np.histogram(external_age, edges)
    weights = counts / counts.sum()
    rows = []
    for model in MODELS:
        pairs = np.asarray(list(internal[model].values()), dtype=float)
        age, error = pairs[:, 0], np.abs(pairs[:, 1] - pairs[:, 0])
        bin_index = np.digitize(age, edges) - 1
        means, usable = [], []
        for k in range(len(counts)):
            keep = bin_index == k
            usable.append(bool(keep.any()))
            means.append(float(error[keep].mean()) if keep.any() else 0.0)
        share = float(weights[np.asarray(usable)].sum())
        rows.append({
            "model": model, "internal_mae": float(error.mean()),
            "expected_mae": float(np.dot(means, weights) / share), "weight_covered": share,
            "smallest_bin": int(min(np.sum(bin_index == k) for k in range(len(counts)))),
        })
    return rows


def analyse(
    c: Cohort,
    internal: Mapping[str, Mapping[str, tuple[float, float]]],
    *,
    overlapping: Sequence[str] = (),
    cfg: EvalConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or EvalConfig()
    buckets, order = _bucket_labels(c.age, cfg)

    teeth = np.where(c.missing_teeth == 0, "0", np.where(c.missing_teeth <= 4, "1-4", ">=5"))
    implant = np.where(c.implant > 0, "ada", "tidak ada")
    levels = np.asarray([str(v) for v in c.level])
    scanners = sorted(set(c.scanner.tolist()))

    expected = reweighted_expectation(internal, c.age)
    metrics = [_model_metrics(c, m, cfg) for m in MODELS]
    for row, reference in zip(expected, metrics, strict=True):
        row["observed_mae"] = reference["mae"]
        row["gap"] = reference["mae"] - row["expected_mae"]

    floored = replace(c, age=c.age + FLOOR_OFFSET)
    sensitivity: dict[str, Any] = {
        "usia_plus_0_5": {
            "mae": {m: float(floored.absolute(m).mean()) for m in MODELS},
            "signed": {m: float(floored.error(m).mean()) for m in MODELS},
            "comparisons": [_comparison_row(floored, t, b, cfg) for t, b in PAIRS],
        },
    }
    if overlapping:
        keep = ~np.isin(np.asarray(c.names), np.asarray(list(overlapping)))
        clean = c.take(keep)
        sensitivity["tanpa_tumpang_tindih"] = {
            "n": len(clean),
            "mae": {m: float(clean.absolute(m).mean()) for m in MODELS},
            "comparisons": [_comparison_row(clean, t, b, cfg) for t, b in PAIRS],
        }

    worst_score = np.max([c.absolute(m) for m in MODELS], axis=0)
    worst = []
    for index in np.argsort(-worst_score)[:25]:
        worst.append({
            "file": c.names[index], "age": float(c.age[index]), "level": int(c.level[index]),
            **{f"a_hat_{SHORT[m]}": float(c.estimate[m][index]) for m in MODELS},
        })

    return {
        "n": len(c),
        "age": {"min": float(c.age.min()), "max": float(c.age.max()),
                "mean": float(c.age.mean()), "median": float(np.median(c.age))},
        "metrics": metrics,
        "correct": _correct_rows(c),
        "discordance": _discordance(c, PRIMARY_TOLERANCE),
        "comparisons": [_comparison_row(c, t, b, cfg) for t, b in PAIRS],
        "by_age": _group_rows(c, buckets, order, "usia", cfg),
        "by_level": _group_rows(c, levels, ["1", "2", "3"], "level BRAR", cfg),
        "level_standardised": _standardised_by_level(c, buckets, order),
        "by_teeth": _group_rows(c, teeth, ["0", "1-4", ">=5"], "gigi hilang", cfg),
        "by_implant": _group_rows(c, implant, ["tidak ada", "ada"], "implan", cfg),
        "by_scanner": _group_rows(c, c.scanner, scanners, "ukuran citra", cfg),
        "uncertainty": _uncertainty(c, buckets, order),
        "expected": expected,
        "sensitivity": sensitivity,
        "worst": worst,
        "overlapping": list(overlapping),
    }


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _n(value: float, digits: int = 2) -> str:
    """Indonesian decimal comma, with a true minus sign."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _pct(value: float, digits: int = 1) -> str:
    return f"{_n(100 * value, digits)}%"


def _ci(low: float, high: float, digits: int = 2) -> str:
    """Interval as Bab IV prints it. A comma would collide with the decimal comma."""
    return f"[{_n(low, digits)}; {_n(high, digits)}]"


def _p(value: float) -> str:
    return "< 0,001" if value < 0.001 else _n(value, 3)


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _pair_name(test: str, baseline: str) -> str:
    return f"{SHORT[test]} terhadap {SHORT[baseline]}"


def _reading_of(row: Mapping[str, Any]) -> str:
    """What one registered comparison licenses, in words fixed in advance."""
    name = _pair_name(row["test"], row["baseline"])
    delta = _n(row["delta"], 3)
    if row["mode"] != "inferential":
        return f"{name}: ΔMAE {delta} tahun, dibaca deskriptif tanpa putusan."
    interval = f"IK 95% {_ci(row['low'], row['high'], 3)}"
    if row["verdict"] == "meaningful improvement":
        strength = "Bootstrap dan Wilcoxon sejalan." if row["tests_agree"] else (
            "Bootstrap dan Wilcoxon tidak sejalan, sehingga putusan ini lemah.")
        return f"{name}: ΔMAE {delta} tahun, {interval}. Keunggulan terkonfirmasi. {strength}"
    if row["delta"] < 0:
        return (f"{name}: ΔMAE {delta} tahun, {interval}. Arahnya sama, tetapi interval "
                "masih memuat nol, sehingga keunggulan belum terkonfirmasi.")
    return (f"{name}: ΔMAE {delta} tahun, {interval}. Arahnya berlawanan dengan "
            "keunggulan yang diuji.")


def _summary(result: Mapping[str, Any]) -> list[str]:
    primary = next(r for r in result["comparisons"]
                   if (r["test"], r["baseline"]) == ("M2_dldl_fixed", "M1_scalar"))
    lines = [_reading_of(r) for r in result["comparisons"]]
    if primary["mode"] == "inferential" and primary["verdict"] == "meaningful improvement":
        lines.insert(0, "**Klaim Bab V bahwa distribusi berlebar tetap lebih akurat daripada "
                        "regresi skalar didukung oleh data eksternal ini.**")
    elif primary["delta"] < 0:
        lines.insert(0, "**Klaim Bab V belum tervalidasi secara eksternal. Arah hasilnya sama, "
                        "tetapi selisihnya tidak terbedakan dari nol.**")
    else:
        lines.insert(0, "**Klaim Bab V tidak terdukung oleh data eksternal ini.**")
    return lines


def render_report(result: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    correct = [r for r in result["correct"] if r["primary"]]
    tol = _n(PRIMARY_TOLERANCE, 0)
    parts = [
        "# Evaluasi eksternal BRAR",
        "",
        "Berkas ini dibangkitkan oleh `notebooks9/01_external_brar.py`. Aturannya terdaftar pada "
        "F0033 sebelum label dibuka. Seluruh angka dibaca dari prediksi per citra.",
        "",
        "## 1. Kesimpulan",
        "",
        *[f"- {line}" for line in _summary(result)],
        "",
        "## 2. Data dan kontrol",
        "",
        f"- Kohort: {result['n']} radiograf, usia {_n(result['age']['min'], 0)} sampai "
        f"{_n(result['age']['max'], 0)} tahun, median {_n(result['age']['median'], 0)}.",
        f"- Sumber: {context['source']}.",
        f"- Reproduksi uji internal: selisih terbesar {_n(context['reproduction_gap'], 4)} tahun "
        f"dari prediksi yang dilaporkan naskah, batas {_n(REPRODUCTION_LIMIT_YEARS, 2)} tahun.",
        f"- Tumpang tindih dengan data penelitian: {len(result['overlapping'])} citra dari "
        f"{context['overlap_candidates']} kandidat.",
        f"- Bukti prediksi buta: SHA-256 berkas prediksi sebelum label dibuka `{context['blind_sha']}`.",
        "",
        "## 3. Metrik utama",
        "",
        "Interval adalah bootstrap persentil 95% dengan 1.000 pengulangan pada seed 20260808, "
        "sama dengan Bab IV.",
        "",
        _table(["Model", "MAE [IK 95%]", "RMSE [IK 95%]", "R² [IK 95%]", "Bias", "Lereng bias/tahun"],
               ([LABELS[r["model"]],
                 f"{_n(r['mae'])} {_ci(r['mae_low'], r['mae_high'])}",
                 f"{_n(r['rmse'])} {_ci(r['rmse_low'], r['rmse_high'])}",
                 f"{_n(r['r2'], 3)} {_ci(r['r2_low'], r['r2_high'], 3)}",
                 _n(r["signed"]), _n(r["slope_per_year"], 3)] for r in result["metrics"])),
        "",
        "Bias positif berarti model menaksir lebih tua. Lereng negatif berarti taksiran tertarik "
        "ke tengah, yaitu pasien tua diremehkan dan pasien muda dilebihkan.",
        "",
        "## 4. Berapa yang benar dan berapa yang salah",
        "",
        f"Definisi utama: **benar** bila kesalahan absolut paling besar {tol} tahun, "
        "**salah** bila melebihinya. Definisi ini ditetapkan sebelum label dibuka.",
        "",
        _table(["Model", "Benar", "Salah", "Persen benar [IK 95%]"],
               ([LABELS[r["model"]], r["benar"], r["salah"],
                 f"{_pct(r['rate'])} [{_pct(r['low'])}; {_pct(r['high'])}]"] for r in correct)),
        "",
        "![Benar dan salah](fig_benar_salah.png)",
        "",
        "Rincian pada setiap ambang:",
        "",
        _table(["Ambang (tahun)", *[SHORT[m] + " benar" for m in MODELS], *[SHORT[m] + " salah" for m in MODELS]],
               ([_n(t, 0),
                 *[f"{r['benar']} ({_pct(r['rate'])})" for r in result["correct"] if r["tolerance"] == t],
                 *[str(r["salah"]) for r in result["correct"] if r["tolerance"] == t]]
                for t in TOLERANCES)),
        "",
        f"Uji McNemar eksak pada ambang {tol} tahun, hanya kasus yang diperoleh satu model saja:",
        "",
        _table(["Pasangan", "Hanya model uji benar", "Hanya pembanding benar", "p", "p Holm"],
               ([_pair_name(r["test"], r["baseline"]), r["test_only"], r["baseline_only"],
                 _p(r["p"]), _p(r["p_holm"])] for r in result["discordance"])),
        "",
        "Akurasi toleransi tetap dibaca sebagai pendukung, seperti pada Bab IV. Putusan keunggulan "
        "hanya berasal dari MAE pada Bagian 5.",
        "",
        "![Usia sebenarnya dan prediksi](fig_sebaran.png)",
        "",
        "## 5. Perbandingan model",
        "",
        "Aturan putusan sama dengan Bab III: ΔMAE negatif dan IK bootstrap berpasangan tidak "
        "memuat nol. Hanya S2 terhadap S1 dan S3 terhadap S2 yang berhak atas putusan.",
        "",
        _table(["Pasangan", "ΔMAE", "IK 95%", "Wilcoxon p", "Selisih terdeteksi (daya 80%)", "Putusan"],
               ([_pair_name(r["test"], r["baseline"]), _n(r["delta"], 3),
                 _ci(r["low"], r["high"], 3) if "low" in r else "-",
                 _p(r["wilcoxon_p"]) if "wilcoxon_p" in r else "-",
                 _n(r["detectable"], 3), r.get("verdict", "deskriptif")]
                for r in result["comparisons"])),
        "",
        "## 6. Hasil per kelompok usia",
        "",
        _group_table(result["by_age"]),
        "",
        "![MAE per usia](fig_mae_usia.png)",
        "",
        "![Selisih per usia](fig_delta_usia.png)",
        "",
        "## 7. Hasil per tingkat resorpsi tulang",
        "",
        _group_table(result["by_level"]),
        "",
        "Level dan usia saling terkait pada kohort ini, sehingga tabel di bawah menyetarakan "
        "seluruh level ke komposisi usia kohort. Baca level dari tabel ini, bukan dari tabel di atas.",
        "",
        _table(["Level", "n", *[f"MAE {SHORT[m]}" for m in MODELS], *[f"Bias {SHORT[m]}" for m in MODELS]],
               ([r["level"], r["n"], *[_n(r[f"mae_{SHORT[m]}"]) for m in MODELS],
                 *[_n(r[f"signed_{SHORT[m]}"]) for m in MODELS]] for r in result["level_standardised"])),
        "",
        "## 8. Kondisi gigi dan ukuran citra",
        "",
        _group_table(result["by_teeth"] + result["by_implant"] + result["by_scanner"]),
        "",
        "## 9. Ketidakpastian model distribusional",
        "",
        "Interval adalah prediksi ± 1,96 s seperti ringkasan lipat-silang, tanpa kalibrasi ulang.",
        "",
        _table(["Model", "Cakupan (nominal 95%)", "Rerata s", "Pearson s dan galat", "Spearman s dan galat"],
               ([LABELS[r["model"]], _pct(r["coverage"]), _n(r["mean_s"]), _n(r["pearson"], 3),
                 _n(r["spearman"], 3)] for r in result["uncertainty"])),
        "",
        "## 10. Selisih dari harapan internal",
        "",
        "MAE internal diberi bobot sebaran usia BRAR. Selisih yang tersisa adalah perkiraan "
        "pergeseran domain, sebab pengaruh komposisi usia sudah dikeluarkan.",
        "",
        _table(["Model", "MAE uji internal", "Harapan pada usia BRAR", "MAE BRAR", "Selisih"],
               ([LABELS[r["model"]], _n(r["internal_mae"]), _n(r["expected_mae"]),
                 _n(r["observed_mae"]), _n(r["gap"])] for r in result["expected"])),
        "",
        "## 11. Analisis sensitivitas",
        "",
        *_sensitivity_lines(result),
        "",
        "## 12. Batasan",
        "",
        "- BRAR adalah kohort periodontal berusia dewasa, sehingga keunggulan pada anak dan remaja "
        "tidak dapat diuji di sini.",
        "- Usia BRAR berupa bilangan bulat, sedangkan usia data penelitian berupa desimal.",
        "- Hanya satu pelatihan per model yang dievaluasi, yaitu model Protokol A.",
        "- Arti kode jenis kelamin tidak dijelaskan dokumen dataset, sehingga analisis per jenis "
        "kelamin tidak dilakukan.",
        f"- {context['provenance_note']}",
        "",
    ]
    return "\n".join(parts)


def _group_table(rows: Sequence[Mapping[str, Any]]) -> str:
    header = ["Faktor", "Kelompok", "n", *[f"MAE {SHORT[m]}" for m in MODELS],
              *[f"Benar {SHORT[m]}" for m in MODELS], "Δ S2−S1 [IK 95%]"]
    body = []
    for r in rows:
        mark = " (n kecil)" if r["small"] else ""
        body.append([
            r["factor"], f"{r['group']}{mark}", r["n"],
            *[_n(r[f"mae_{SHORT[m]}"]) for m in MODELS],
            *[f"{r[f'benar_{SHORT[m]}']}/{r['n']}" for m in MODELS],
            f"{_n(r['delta_S2_S1'], 2)} {_ci(r['low_S2_S1'], r['high_S2_S1'])}",
        ])
    return _table(header, body) + "\n\nTabel kelompok bersifat eksploratif dan tidak membawa putusan."


def _sensitivity_lines(result: Mapping[str, Any]) -> list[str]:
    plus = result["sensitivity"]["usia_plus_0_5"]
    lines = ["Bila usia bilangan bulat BRAR hasil pembulatan ke bawah, usia sebenarnya rata-rata "
             "0,5 tahun lebih tinggi:", ""]
    lines.append(_table(["Model", "MAE", "Bias"],
                        ([LABELS[m], _n(plus["mae"][m]), _n(plus["signed"][m])] for m in MODELS)))
    lines += ["", *[f"- {_reading_of(r)}" for r in plus["comparisons"]]]
    clean = result["sensitivity"].get("tanpa_tumpang_tindih")
    if clean:
        lines += ["", f"Tanpa citra yang tumpang tindih, n = {clean['n']}:", "",
                  *[f"- {_reading_of(r)}" for r in clean["comparisons"]]]
    return lines


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def draw_figures(c: Cohort, result: Mapping[str, Any], out: Path) -> list[Path]:
    """Four PNG figures at print resolution, one colour per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ink, muted, hairline = "#0f172a", "#475569", "#e2e8f0"
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": hairline, "axes.labelcolor": muted, "text.color": ink,
        "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": hairline,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100,
    })
    written: list[Path] = []

    def save(fig: Any, name: str) -> None:
        path = Path(out) / name
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(path)

    # Actual against estimated, with the band that counts as right.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, sharey=True)
    limits = (10.0, 85.0)
    line = np.asarray(limits)
    for axis, model in zip(axes, MODELS, strict=True):
        right = c.absolute(model) <= PRIMARY_TOLERANCE
        axis.fill_between(line, line - PRIMARY_TOLERANCE, line + PRIMARY_TOLERANCE,
                          color=hairline, alpha=0.7, linewidth=0, zorder=0)
        axis.plot(line, line, color=muted, linewidth=1)
        axis.scatter(c.age, c.estimate[model], s=7, color=COLOURS[model], alpha=0.45, linewidths=0)
        axis.set(xlim=limits, ylim=limits, xlabel="Usia sebenarnya (tahun)", aspect="equal")
        axis.set_title(f"{LABELS[model]}\n{int(right.sum())} benar, {int((~right).sum())} salah",
                       fontsize=9, loc="left")
    axes[0].set_ylabel("Usia prediksi (tahun)")
    save(fig, "fig_sebaran.png")

    # Right and wrong counts, the number the revision asks for.
    rows = [r for r in result["correct"] if r["primary"]]
    fig, axis = plt.subplots(figsize=(6.5, 2.1))
    positions = np.arange(len(rows))[::-1]
    for y, row in zip(positions, rows, strict=True):
        axis.barh(y, row["benar"], color=COLOURS[row["model"]], height=0.55)
        axis.barh(y, row["salah"], left=row["benar"] + 4, color="#cbd5e1", height=0.55)
        axis.text(row["benar"] / 2, y, f"{row['benar']} benar", ha="center", va="center", color="white")
        axis.text(row["benar"] + 4 + row["salah"] / 2, y, f"{row['salah']} salah",
                  ha="center", va="center", color=ink)
    axis.set_yticks(positions, [LABELS[r["model"]] for r in rows])
    axis.set_xlabel(f"Jumlah radiograf (benar: kesalahan paling besar {PRIMARY_TOLERANCE:.0f} tahun)")
    axis.grid(False)
    axis.spines["left"].set_visible(False)
    save(fig, "fig_benar_salah.png")

    # MAE across age groups.
    groups = result["by_age"]
    x = np.arange(len(groups))
    fig, axis = plt.subplots(figsize=(6.5, 3))
    markers = {"M1_scalar": "o", "M2_dldl_fixed": "s", "M3_dldl_adaptive": "^"}
    for model in MODELS:
        axis.plot(x, [g[f"mae_{SHORT[model]}"] for g in groups], color=COLOURS[model], linewidth=2,
                  marker=markers[model], markersize=6, label=LABELS[model])
    axis.set_xticks(x, [f"{g['group']}\nn={g['n']}" for g in groups])
    axis.set(ylabel="MAE (tahun)", xlabel="Kelompok usia (tahun)", ylim=(0, None))
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False)
    save(fig, "fig_mae_usia.png")

    # Delta S2 - S1 per age group, the comparison the revision is about.
    fig, axis = plt.subplots(figsize=(6.5, 2.8))
    delta = np.asarray([g["delta_S2_S1"] for g in groups])
    low = np.asarray([g["low_S2_S1"] for g in groups])
    high = np.asarray([g["high_S2_S1"] for g in groups])
    axis.axhline(0, color=muted, linewidth=1)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _n(float(v), 1)))
    axis.errorbar(x, delta, yerr=[delta - low, high - delta], fmt="s", color=COLOURS["M2_dldl_fixed"],
                  markersize=6, capsize=3, linewidth=1.5)
    axis.set_xticks(x, [f"{g['group']}\nn={g['n']}" for g in groups])
    axis.set(ylabel="ΔMAE S2 − S1 (tahun)", xlabel="Kelompok usia (tahun), negatif berarti S2 lebih akurat")
    axis.grid(axis="x", visible=False)
    save(fig, "fig_delta_usia.png")
    return written
