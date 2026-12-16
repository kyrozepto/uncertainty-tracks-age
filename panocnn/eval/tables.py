"""Assemble the thesis tables from persisted run artifacts.

Reads ``predictions_*.csv`` and ``isolation.json`` from each run directory. No
model is loaded and no inference is re-run, which is what makes the whole report
reproducible from committed files.

Section order is deliberate. The width-saturation fraction is printed **above**
the correlation table, because ch03:1138-1174 predicts sigma will pile against
its upper bound, and a reader who meets the correlations first will have already
formed a view by the time the caveat arrives.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import EvalConfig
from ..utils import read_json
from .calibration import calibration_report
from .metrics import bucket_metrics, point_metrics, sex_metrics
from .metrics import in_bucket as _in_bucket
from .predict import PredictionRow, read_predictions
from .report import Comparison, compare, render_comparison, saturation_note
from .stats import (
    bootstrap_ci,
    bootstrap_indexed_ci,
    correlation_pair,
    partial_correlation,
    saturation_fraction,
)

__all__ = [
    "RunResult",
    "load_runs",
    "build_report",
    "width_diagnostics",
    "bucket_table",
    "sex_table",
    "secondary_bucket_section",
    "calibration_section",
    "representation_table",
    "representation_section",
    "cost_table",
]


@dataclass(frozen=True, slots=True)
class RunResult:
    """One trained cell, as read back from disk."""

    id: str
    rows: tuple[PredictionRow, ...]
    isolation: dict[str, Any] | None = None
    history: tuple[dict[str, str], ...] = ()

    @property
    def errors(self) -> list[float]:
        return [r.abs_err for r in self.rows]

    @property
    def has_width(self) -> bool:
        return any(r.sigma == r.sigma for r in self.rows)  # any non-NaN

    @property
    def has_spread(self) -> bool:
        return any(r.s == r.s for r in self.rows)


def load_runs(runs_dir: str | Path, *, subset: str = "test") -> dict[str, RunResult]:
    """Load every run directory that has a prediction table."""
    runs: dict[str, RunResult] = {}
    for directory in sorted(Path(runs_dir).iterdir()):
        predictions = directory / f"predictions_{subset}.csv"
        if not predictions.is_file():
            continue
        isolation_path = directory / "isolation.json"
        runs[directory.name] = RunResult(
            id=directory.name,
            rows=tuple(read_predictions(predictions)),
            isolation=read_json(isolation_path) if isolation_path.is_file() else None,
            history=_read_history(directory / "history.csv"),
        )
    return runs


def _read_history(path: Path) -> tuple[dict[str, str], ...]:
    """Per-epoch training record, absent for an out-of-fold directory."""
    if not path.is_file():
        return ()
    import csv

    with open(path, encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(_escape(h) for h in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_escape(str(cell)) for cell in row) + " |")
    return "\n".join(lines)


def _escape(text: str) -> str:
    """A bare pipe would end the cell -- and |e| appears in several headers."""
    return text.replace("|", r"\|")


def _fmt(value: float, digits: int = 4) -> str:
    return "n/a" if value != value else f"{value:.{digits}f}"


def _interval(ci: Any, digits: int = 4) -> str:
    return f"[{_fmt(ci.low, digits)}, {_fmt(ci.high, digits)}]"


def _rmse_over(indices: Sequence[int], actual: Sequence[float], predicted: Sequence[float]) -> float:
    residuals = [predicted[i] - actual[i] for i in indices]
    return math.sqrt(sum(e * e for e in residuals) / len(residuals)) if residuals else math.nan


def _r2_over(indices: Sequence[int], actual: Sequence[float], predicted: Sequence[float]) -> float:
    selected = [actual[i] for i in indices]
    if len(selected) < 2:
        return math.nan
    mean_actual = sum(selected) / len(selected)
    ss_tot = sum((a - mean_actual) ** 2 for a in selected)
    ss_res = sum((predicted[i] - actual[i]) ** 2 for i in indices)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan


def metrics_table(runs: dict[str, RunResult], cfg: EvalConfig) -> str:
    """Point metrics, each with its bootstrap interval.

    ch03:1649 asks for an interval on MAE, RMSE, R-squared and per-group MAE
    alike. MAE resamples its per-sample errors; RMSE and R-squared need the actual
    and predicted age together, so they resample rows via
    :func:`bootstrap_indexed_ci`.
    """
    rows = []
    for run in runs.values():
        actual = [r.a for r in run.rows]
        predicted = [r.a_hat for r in run.rows]
        metrics = point_metrics(actual, predicted, tolerances=cfg.tolerance_years)

        mae_ci = bootstrap_ci(
            run.errors, n_resamples=cfg.bootstrap_n, level=cfg.ci_level, seed=cfg.bootstrap_seed
        )
        rmse_ci = bootstrap_indexed_ci(
            len(run.rows),
            lambda idx, a=actual, p=predicted: _rmse_over(idx, a, p),
            n_resamples=cfg.bootstrap_n,
            level=cfg.ci_level,
            seed=cfg.bootstrap_seed,
        )
        r2_ci = bootstrap_indexed_ci(
            len(run.rows),
            lambda idx, a=actual, p=predicted: _r2_over(idx, a, p),
            n_resamples=cfg.bootstrap_n,
            level=cfg.ci_level,
            seed=cfg.bootstrap_seed,
        )

        rows.append(
            [
                run.id,
                metrics.n,
                f"{_fmt(metrics.mae)} {_interval(mae_ci)}",
                f"{_fmt(metrics.rmse)} {_interval(rmse_ci)}",
                f"{_fmt(metrics.r2)} {_interval(r2_ci)}",
                f"{metrics.signed_error:+.4f}",
                _fmt(metrics.tolerance.get(1.0, float('nan')), 3),
                _fmt(metrics.tolerance.get(5.0, float('nan')), 3),
            ]
        )
    headers = [
        "cell",
        "n",
        "MAE [95% CI]",
        "RMSE [95% CI]",
        "R2 [95% CI]",
        "signed",
        "CS@1",
        "CS@5",
    ]
    return _markdown_table(headers, rows)


def bucket_table(runs: dict[str, RunResult], cfg: EvalConfig) -> str:
    """Per-age-group MAE with its interval. Mandatory alongside the aggregate (ch03:1475).

    The oldest groups hold the fewest images, so their MAE is also the least
    stable. Printing it bare invites reading a difference that a few dozen samples
    cannot support, which is exactly what the interval prevents.
    """
    labels = [b.label for b in bucket_metrics([25.0], [25.0], cfg.buckets)]
    rows = []
    for run in runs.values():
        cells = [run.id]
        for low, high in cfg.buckets:
            errors = [r.abs_err for r in run.rows if _in_bucket(r.a, low, high)]
            if not errors:
                cells.append("n/a (n=0)")
                continue
            ci = bootstrap_ci(
                errors, n_resamples=cfg.bootstrap_n, level=cfg.ci_level, seed=cfg.bootstrap_seed
            )
            mae = sum(errors) / len(errors)
            cells.append(f"{_fmt(mae, 3)} {_interval(ci, 3)} (n={len(errors)})")
        rows.append(cells)
    return _markdown_table(["cell", *labels], rows)


def sex_table(runs: dict[str, RunResult], cfg: EvalConfig) -> str:
    """MAE by recorded sex.

    ch03:146 keeps the 1.86 : 1 imbalance as a stated limit on the claims. This is
    the check that turns the caveat into a number; the column has always been in
    the prediction table and had no reader.
    """
    groups: list[str] = []
    for run in runs.values():
        for entry in sex_metrics(run.rows):
            if entry["sex"] not in groups:
                groups.append(entry["sex"])
    groups.sort()

    rows = []
    for run in runs.values():
        by_sex = {e["sex"]: e for e in sex_metrics(run.rows)}
        cells = [run.id]
        for sex in groups:
            entry = by_sex.get(sex)
            if entry is None:
                cells.append("n/a")
                continue
            errors = [r.abs_err for r in run.rows if (r.sex or "unknown") == sex]
            ci = bootstrap_ci(
                errors, n_resamples=cfg.bootstrap_n, level=cfg.ci_level, seed=cfg.bootstrap_seed
            )
            cells.append(f"{_fmt(entry['mae'], 3)} {_interval(ci, 3)} (n={entry['n']})")
        rows.append(cells)
    return _markdown_table(["cell", *groups], rows)


def width_diagnostics(run: RunResult, sigma_max: float, cfg: EvalConfig) -> str:
    """Saturation first, then the correlation grid it qualifies."""
    sigmas = [r.sigma for r in run.rows]
    spreads = [r.s for r in run.rows]
    ages = [r.a for r in run.rows]
    errors = [r.abs_err for r in run.rows]

    fraction = saturation_fraction(sigmas, sigma_max, tolerance=cfg.saturation_tol)

    lines = [
        f"### Width diagnostics -- {run.id}",
        "",
        saturation_note(fraction, cfg.saturation_tol),
        "",
    ]

    rows = []
    for name, values in (("sigma (target width)", sigmas), ("s (predicted spread)", spreads)):
        if not any(v == v for v in values):
            continue
        with_age = correlation_pair(values, ages)
        with_error = correlation_pair(values, errors)
        rows.append(
            [
                name,
                f"{_fmt(with_age.pearson, 3)} / {_fmt(with_age.spearman, 3)}",
                f"{_fmt(with_error.pearson, 3)} / {_fmt(with_error.spearman, 3)}",
                _fmt(partial_correlation(values, errors, ages), 3),
                _fmt(partial_correlation(values, errors, ages, method="spearman"), 3),
            ]
        )

    lines.append(
        _markdown_table(
            [
                "width",
                "vs age (P/S)",
                "vs |e| raw (P/S)",
                "vs |e| age-controlled (P)",
                "vs |e| age-controlled (S)",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "The age-controlled column is the primary reading: a raw correlation that "
        "does not survive it reflects the age trend rather than per-case difficulty."
    )
    return "\n".join(lines)


def comparison_section(
    runs: dict[str, RunResult], pairs: Sequence[tuple[str, str]], cfg: EvalConfig
) -> tuple[str, list[Comparison]]:
    """Render comparisons, aligning the two runs on shared image ids."""
    lines: list[str] = []
    comparisons: list[Comparison] = []

    for test_id, baseline_id in pairs:
        if test_id not in runs or baseline_id not in runs:
            lines.append(f"- {test_id} vs {baseline_id}: not available")
            continue

        test_errors, baseline_errors = _align(runs[test_id], runs[baseline_id])
        comparison = compare(test_id, baseline_id, test_errors, baseline_errors, cfg)
        comparisons.append(comparison)
        lines.append(f"- {render_comparison(comparison)}")

    return "\n".join(lines), comparisons


def _align(test: RunResult, baseline: RunResult) -> tuple[list[float], list[float]]:
    """Match rows by image id.

    Paired statistics are meaningless unless both models were measured on the
    same images, so the pairing is constructed here rather than assumed from
    row order.
    """
    baseline_by_id = {r.id: r.abs_err for r in baseline.rows}
    shared = [(r.abs_err, baseline_by_id[r.id]) for r in test.rows if r.id in baseline_by_id]
    if not shared:
        raise ValueError(
            f"{test.id} and {baseline.id} share no image ids; a paired comparison "
            "requires both models evaluated on the same samples"
        )
    return [a for a, _ in shared], [b for _, b in shared]


def ablation_section(runs: dict[str, RunResult], cfg: EvalConfig) -> str:
    """Descriptive readings for every ablation arm against its own reference.

    Each arm is compared with the reference recorded in its isolation report, so
    the pairing comes from the sweep definition rather than from name matching.
    ``compare`` refuses these a verdict, so the deltas are reported against the
    detectability threshold and nothing more.
    """
    lines: list[str] = []
    for run in sorted(runs.values(), key=lambda r: r.id):
        isolation = run.isolation
        if not isolation:
            continue
        reference_id = isolation.get("reference_id")
        if not reference_id or reference_id == run.id or reference_id not in runs:
            continue

        test_errors, baseline_errors = _align(run, runs[reference_id])
        comparison = compare(run.id, reference_id, test_errors, baseline_errors, cfg)
        status = "" if isolation.get("status") == "isolated" else " [confounded]"
        lines.append(f"- {render_comparison(comparison)}{status}")

    if not lines:
        return "No ablation arms with a recorded reference."
    return "\n".join(lines)


def secondary_bucket_section(
    runs: dict[str, RunResult],
    cfg: EvalConfig,
    *,
    labels: Sequence[str],
    reference_id: str,
    arms: Sequence[str],
    sweep_id: str = "",
) -> str:
    """The pre-registered secondary read for a sweep that declares one.

    ch03:1417 fixes A4's deciding read before any result exists: if resolution acts
    by losing small markers, the effect belongs in the two oldest age groups. The
    labels come from the sweep file's ``report.secondary_buckets``, so the groups
    cannot be chosen afterwards to match whichever one happened to move.

    A directional statement needs both readings: an aggregate below the threshold
    with both oldest groups moving the same way past it is an effect confined to
    the tail of the age distribution, not an effect on the whole population.
    """
    wanted = [(lo, hi) for lo, hi in cfg.buckets if _label(lo, hi) in labels]
    if not wanted or reference_id not in runs:
        return f"Secondary read unavailable for {sweep_id or 'this group'}."

    def bucket_mae(run: RunResult, low: float | None, high: float | None) -> float:
        errors = [r.abs_err for r in run.rows if _in_bucket(r.a, low, high)]
        return sum(errors) / len(errors) if errors else math.nan

    reference = runs[reference_id]
    rows = []
    for arm in arms:
        if arm not in runs or arm == reference_id:
            continue
        run = runs[arm]
        aggregate_delta = _average(run.errors) - _average(reference.errors)
        cells: list[Any] = [arm, f"{aggregate_delta:+.4f} ({_reading(aggregate_delta, cfg)})"]
        for low, high in wanted:
            delta = bucket_mae(run, low, high) - bucket_mae(reference, low, high)
            cells.append(f"{delta:+.4f} ({_reading(delta, cfg)})")
        rows.append(cells)

    if not rows:
        return f"Secondary read unavailable for {sweep_id or 'this group'}."

    header = f"Pre-registered secondary read against `{reference_id}`"
    return "\n".join(
        [
            header + f" (groups fixed in advance: {', '.join(labels)}).",
            "",
            _markdown_table(
                ["arm", "dMAE aggregate", *[f"dMAE {label}" for label in labels]], rows
            ),
            "",
            f"Readings are against the {cfg.mde_years:g}-year detectability threshold. "
            "An aggregate below the threshold with both registered groups shifting the same "
            "way beyond it is an effect confined to the tail of the age distribution.",
        ]
    )


def _average(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _label(low: float | None, high: float | None) -> str:
    from .metrics import bucket_label

    return bucket_label(low, high)


def _reading(delta: float, cfg: EvalConfig) -> str:
    from .report import MDEReading

    if abs(delta) < cfg.mde_years:
        return str(MDEReading.BELOW_THRESHOLD)
    return str(MDEReading.LOWER if delta < 0 else MDEReading.HIGHER)


def calibration_section(run: RunResult, cfg: EvalConfig) -> str:
    """Coverage and reliability of the predicted spread, for one cell.

    Exploratory and post-hoc: ch03 registers the width diagnostics as correlations
    and nothing more. The heading says so, because a reader meeting a coverage
    table has every reason to assume it was planned.
    """
    result = calibration_report(run.rows, cfg)
    if not result.get("available"):
        return ""

    lines = [
        f"### Interval calibration -- {run.id}",
        "",
        "Exploratory, post-hoc, and outside the registered campaign "
        "(`experiments/deviations.md`). No verdict attaches to any number here. "
        "Computed from the predicted spread `s`, which both distributional variants "
        "produce, so the two are readable against each other.",
        "",
        _markdown_table(
            ["z", "nominal", "empirical", "gap", "n"],
            [
                [
                    f"{row['z']:g}",
                    f"{row['nominal']:.1%}",
                    f"{row['empirical']:.1%}",
                    f"{row['gap']:+.1%}",
                    row["n"],
                ]
                for row in result["coverage"]
            ],
        ),
        "",
        "A negative gap means the interval is too narrow to be quoted at that level; "
        "a positive gap means it is too wide to narrow anything down.",
        "",
        "Coverage at z = 1.96 per age group -- an aggregate at the nominal level can "
        "hide intervals far too wide for children and far too narrow for older adults:",
        "",
        _markdown_table(
            ["age group", "n", "empirical", "nominal"],
            [
                [row["bucket"], row["n"], _pct(row["empirical"]), _pct(row["nominal"])]
                for row in result["coverage_by_bucket"]
            ],
        ),
        "",
        "Reliability, over equal-count deciles of the predicted spread. A ratio of 1.0 "
        "is calibrated; above 1.0 the spread understates the error realised in that decile:",
        "",
        _markdown_table(
            ["decile", "n", "mean s", "realised RMSE", "ratio"],
            [
                [
                    row["decile"],
                    row["n"],
                    _fmt(row["mean_width"], 3),
                    _fmt(row["realised_rmse"], 3),
                    _fmt(row["ratio"], 3),
                ]
                for row in result["reliability"]
            ],
        ),
        "",
        "Ordering and calibration are different claims: a spread can rank cases by "
        "difficulty while carrying no usable scale, and the registered correlations "
        "speak only to the first.",
    ]
    return "\n".join(lines)


def _pct(value: float) -> str:
    return "n/a" if value != value else f"{value:.1%}"


def _any_features(runs_dir: str | Path, runs: dict[str, RunResult], subset: str) -> bool:
    """Whether `panocnn explain` has run for any cell here. Cheap: no file is opened."""
    from .explain import features_path

    return any(features_path(Path(runs_dir) / run_id, subset).is_file() for run_id in runs)


def representation_table(
    runs_dir: str | Path, runs: dict[str, RunResult], *, subset: str = "test", k: int = 10
) -> str:
    """Ordinality of each cell's pooled feature, for the cells that carry one.

    Reads ``features_<subset>.npz``, which ``panocnn explain`` writes and most
    campaigns write for the three Layer 1 cells only. A cell without one is
    omitted rather than reported as a gap: this is an extension, not a row of the
    pre-registered table.
    """
    from .explain import features_path, read_features, representation_metrics

    rows, dims, ks, chances = [], set(), set(), []
    for run in sorted(runs.values(), key=lambda r: r.id):
        path = features_path(Path(runs_dir) / run.id, subset)
        if not path.is_file():
            continue
        _, features, ages = read_features(path)
        try:
            metrics = representation_metrics(features, ages.tolist(), k=k)
        except ValueError:
            continue
        dims.add(metrics.dim)
        ks.add(metrics.k)
        chances.append(metrics.chance_dispersion)
        rows.append(
            [
                run.id,
                metrics.n,
                f"{metrics.spearman_pc1:.3f}",
                _pct(metrics.pc1_variance),
                f"{metrics.neighbour_dispersion:.2f}",
                f"{metrics.dispersion_ratio:.3f}",
                f"{metrics.knn_mae:.3f}",
            ]
        )

    if not rows:
        return (
            f"No `features_{subset}.npz` under these run directories; run notebook 06 "
            "(`panocnn explain`) for the cells whose panels the chapter shows."
        )

    return "\n".join(
        [
            _markdown_table(
                ["cell", "n", "rho age~PC1 (abs)", "var PC1", f"dispersi k={min(ks)}",
                 "rasio thd acak", "kNN MAE (th)"],
                rows,
            ),
            "",
            f"Feature dimension: {', '.join(str(d) for d in sorted(dims))}. Neighbourhoods are "
            f"taken in that space, not in any projection of it. {_chance_note(chances)}",
        ]
    )


def _chance_note(chances: Sequence[float]) -> str:
    """The denominator of the ratio column, said once -- or flagged when it is not one.

    Every arm is scored on the same held-out subset, which `audit_subsets` refuses
    to let the report assume without checking, so the chance dispersion is one
    number for the whole table. Printing the first and calling it "this subset"
    would still be a claim, so the spread is checked rather than trusted: if two
    cells disagree the note says so, because a ratio column whose denominators
    differ is not a column that can be read down.
    """
    low, high = min(chances), max(chances)
    meaning = (
        "the value the k-neighbour dispersion takes when the representation carries no age "
        "information, which is what the ratio column divides by"
    )
    if high - low > 0.01:
        return (
            f"Chance dispersion is not one number here: {low:.2f} to {high:.2f} years across "
            f"these cells, which means they were not scored on the same ages. It is {meaning}, "
            "so each ratio divides by its own cell's value and the column cannot be read down."
        )
    return f"Chance dispersion for this subset is {low:.2f} years -- {meaning}."


def representation_section(
    runs_dir: str | Path, runs: dict[str, RunResult], *, subset: str = "test", k: int = 10
) -> str:
    """The table, with what each column may and may not be read as."""
    return "\n".join(
        [
            "Post-hoc and exploratory, logged in `experiments/deviations.md` beside the "
            "attribution panels. Nothing in chapters one to three registers it and no "
            "significance verdict attaches to it.",
            "",
            "The chapter's mechanism claim is that a target ordered over a support should "
            "leave the representation ordered. A projection is a picture of that claim, not "
            "evidence for it: what a t-SNE map looks like depends on its perplexity, and it "
            "distorts global distance by construction. These columns are the claim measured "
            "in the feature space itself, where no projection has been applied:",
            "",
            "- `rho age~PC1` -- rank correlation between age and the first principal "
            "component, as a magnitude because an eigenvector's sign is arbitrary. The "
            "global reading. `var PC1` says how much of the feature variance that one "
            "direction holds, which bounds how much the correlation can mean.",
            "- `dispersi` -- mean age gap in years between an image and its k nearest "
            "neighbours. The local reading. `rasio thd acak` divides it by the gap between "
            "two images drawn at random, so 0.20 reads as neighbours five times closer in "
            "age than chance, on any age distribution.",
            "- `kNN MAE` -- leave-one-out k-nearest-neighbour regression on the features "
            "alone, in years. How much age survives in the representation without the head "
            "trained to read it.",
            "",
            representation_table(runs_dir, runs, subset=subset, k=k),
        ]
    )


def cost_table(runs: dict[str, RunResult]) -> str:
    """Wall-clock training cost per cell, from the per-epoch history."""
    rows = []
    for run in sorted(runs.values(), key=lambda r: r.id):
        if not run.history:
            continue
        seconds = [float(e.get("seconds") or 0.0) for e in run.history]
        total = sum(seconds)
        rows.append(
            [
                run.id,
                len(run.history),
                f"{total / 60.0:.1f}",
                f"{(total / len(seconds)) / 60.0:.2f}" if seconds else "n/a",
            ]
        )

    if not rows:
        return "No per-epoch history under these run directories."

    total_hours = sum(float(r[2]) for r in rows) / 60.0
    return "\n".join(
        [
            _markdown_table(["cell", "epochs", "total (min)", "per epoch (min)"], rows),
            "",
            f"Total across the cells listed: {total_hours:.2f} GPU-hours of wall clock.",
        ]
    )


def oof_section(runs_dir: str | Path) -> str:
    """Whether the out-of-fold sets exist and whether they may be read as paired."""
    summaries = sorted(Path(runs_dir).glob("oof_*.json"))
    if not summaries:
        return (
            "No out-of-fold summary under this directory. Protocol B is assembled by "
            "`panocnn aggregate-oof`; without it the five per-fold tables are not an "
            "out-of-fold set."
        )

    lines: list[str] = []
    for path in summaries:
        summary = read_json(path)
        if summary.get("status") == "incomplete":
            lines.append(f"- `{path.name}`: incomplete -- {summary.get('error')}")
            continue

        groups = ", ".join(f"{g['model']} (n={g['n']})" for g in summary.get("groups", []))
        lines.append(f"- `{summary['sweep_id']}`: {groups}")

        match = summary.get("fold_match") or {}
        if summary.get("paired_tests_apply"):
            n_models = len(match.get("models") or summary.get("groups", []))
            lines.append(
                f"  - fold-matched: all {n_models} models saw identical folds under identical "
                "seeds, so the paired bootstrap and the Wilcoxon test apply (ch03:282)."
            )
        else:
            lines.append(
                "  - NOT fold-matched, so ch03:1654 applies: the out-of-fold result is an "
                "unpaired comparison and no paired test is reported. Reasons: "
                + "; ".join(match.get("violations", []))
            )
    return "\n".join(lines)


def confounded_section(runs: dict[str, RunResult]) -> str:
    """Cells excluded from directional conclusions, with their reasons named."""
    rows = []
    for run in runs.values():
        isolation = run.isolation
        if isolation and isolation.get("status") == "confounded":
            rows.append([run.id, ", ".join(isolation.get("violations", []))])

    if not rows:
        return "No confounded cells: every ablation arm varies exactly its declared factor."
    return (
        "These cells changed more than one factor and are reported for completeness "
        "only; they do not support a directional conclusion.\n\n"
        + _markdown_table(["cell", "co-varying factors"], rows)
    )


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------

# Only these pairs may carry a verdict; the reporting layer enforces it again
# when each Comparison is constructed.
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("M2_dldl_fixed", "M1_scalar"),
    ("M3_dldl_adaptive", "M2_dldl_fixed"),
)


def _secondary_sections(runs: dict[str, RunResult], cfg: EvalConfig) -> list[str]:
    """One section per sweep that pre-registers a secondary age-group read."""
    from ..exp.sweep import load_sweep

    sweeps_dir = Path(__file__).resolve().parents[2] / "configs" / "sweeps"
    if not sweeps_dir.is_dir():
        return []

    sections: list[str] = []
    for path in sorted(sweeps_dir.glob("*.yaml")):
        try:
            sweep = load_sweep(path)
        except Exception:  # noqa: BLE001 - a malformed sweep is not this function's error
            continue
        labels = sweep.secondary_buckets
        if not labels or not sweep.reference_cell:
            continue

        # The reference arm of every ablation reuses an already-trained main
        # model, so it has no run directory of its own; the run to read is the
        # one it declares it reuses.
        reference = sweep.cell(sweep.reference_cell)
        reference_id = reference.reuse_run or reference.id
        arms = [c.reuse_run or c.id for c in sweep.cells]
        if reference_id not in runs or not any(arm in runs for arm in arms):
            continue

        sections += [
            f"## Secondary read -- {sweep.id}",
            "",
            secondary_bucket_section(
                runs,
                cfg,
                labels=labels,
                reference_id=reference_id,
                arms=arms,
                sweep_id=sweep.id,
            ),
            "",
        ]
    return sections


def build_report(
    runs_dir: str | Path,
    cfg: EvalConfig,
    *,
    subset: str = "test",
    pairs: Sequence[tuple[str, str]] = DEFAULT_PAIRS,
    sigma_max: float = 5.0,
) -> str:
    """The full markdown report, in the order a reader should meet it."""
    runs = load_runs(runs_dir, subset=subset)
    if not runs:
        raise FileNotFoundError(
            f"no prediction tables under {runs_dir}; run `panocnn predict` for each cell first"
        )

    sections = [
        f"# PanoCNN results ({subset} subset)",
        "",
        f"Cells: {len(runs)}. Every number below is computed from persisted per-sample "
        "predictions; no inference was re-run.",
        "",
        "## Point metrics",
        "",
        metrics_table(runs, cfg),
        "",
        "## Per-age-group MAE",
        "",
        bucket_table(runs, cfg),
        "",
        "## MAE by sex",
        "",
        "Reported because the population is imbalanced (ch03:146), which bounds the "
        "claims rather than being corrected by the design.",
        "",
        sex_table(runs, cfg),
        "",
        "## Pre-registered comparisons",
        "",
        f"Significance verdicts apply to these {len(pairs)} comparisons only. Every other "
        f"cell is descriptive, read against a detectability threshold of "
        f"{cfg.mde_years:g} years.",
        "",
    ]

    body, _ = comparison_section(runs, pairs, cfg)
    sections += [body, ""]

    sections += [
        "## Ablation cells (descriptive)",
        "",
        "Point differences against each arm's own reference. No significance verdict "
        "applies here; a difference below the threshold is reported as no shift, which "
        "is a valid result rather than a failed hypothesis.",
        "",
        ablation_section(runs, cfg),
        "",
    ]

    sections += _secondary_sections(runs, cfg)

    for run in runs.values():
        if run.has_width:
            sections += [width_diagnostics(run, sigma_max, cfg), ""]

    calibration = [calibration_section(run, cfg) for run in runs.values() if run.has_spread]
    calibration = [block for block in calibration if block]
    if calibration:
        sections += ["## Interval calibration (exploratory)", ""]
        for block in calibration:
            sections += [block, ""]

    if _any_features(runs_dir, runs, subset):
        sections += [
            "## Representation ordinality (exploratory)",
            "",
            representation_section(runs_dir, runs, subset=subset),
            "",
        ]

    sections += [
        "## Out-of-fold assembly (Protocol B)",
        "",
        oof_section(runs_dir),
        "",
        "## Training cost",
        "",
        cost_table(runs),
        "",
        "## Factor isolation",
        "",
        confounded_section(runs),
        "",
    ]
    return "\n".join(sections)
