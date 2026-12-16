"""Post-registration comparisons, kept structurally apart from the registered ones.

ch03:1637-1640 permits significance verdicts for exactly two comparisons, and
:mod:`panocnn.eval.report` enforces that by construction: :func:`report.compare`
returns ``mode="descriptive"`` with ``ci=None`` for anything else, so a cell
outside the whitelist cannot obtain an interval on the difference at all. That is
the right behaviour for the thesis body, and it is the reason this module exists
rather than a widened whitelist -- the distillation experiment (Lampiran G) is
outside the registered design and must stay outside it, while still being
measured with instruments strong enough to say anything at all.

So the rule here is inverted and made explicit: **every comparison in this file
is exploratory, and none of them carries a verdict.**
:class:`~panocnn.eval.report.Verdict` is never constructed, ``compare`` is never
called, and the rendered text goes through the same
:func:`~panocnn.eval.report.check_vocabulary` linter as the registered report, so
reserved comparative language cannot leak into an appendix either.

What it does provide, from the same routines the body uses:

* the paired bootstrap and the Wilcoxon test (ch03:1620-1628), at the registered
  settings, because measuring an exploratory arm with a weaker instrument than
  the registered one would make the two incomparable;
* McNemar's exact test on CS@5, which is new. MAE is a mean and hides whether a
  change moved many predictions slightly or a few predictions across a threshold;
  the tolerance metric is a paired binary outcome and has its own test;
* the width-collapse diagnostic, promoted to a **precondition**. A distilled arm
  whose sigma has stopped varying is no longer the model class it is being
  compared against, and that has to be visible above the deltas rather than below
  them.

The n = 5202 out-of-fold pool resolves a difference of roughly 0.03 years, which
is well under the 0.14-year readability threshold ch04:184 fixes in advance and
forbids retuning. A CI that excludes zero on a delta below that threshold is
therefore an expected outcome, and it is reported as *resolved but under the
threshold* -- not as an improvement. :func:`reading` is the only place that
sentence is produced.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import EvalConfig
from .metrics import bucket_label, in_bucket, point_metrics
from .oof import verify_fold_match
from .stats import (
    ConfidenceInterval,
    paired_bootstrap,
    saturation_fraction,
    wilcoxon_signed_rank,
)
from .tables import RunResult, load_runs

__all__ = [
    "ExploratoryComparison",
    "align_on_ids",
    "compare_exploratory",
    "mcnemar_exact",
    "reading",
    "build_exploratory_report",
    "DISTILL_PAIRS",
    "REGISTERED_PAIRS_OOF",
    "TRAIN_FRACTION_PAIRS",
]


# The distillation arms, and what each one is measured against. Written here
# before the runs rather than chosen after the numbers are in.
#
# D3 vs M3 is the headline. D2 vs C2 is the one that decides whether the headline
# means anything: C2 is the same warm start on the same schedule with the teacher
# term switched off, so a D3-vs-M3 delta that C2 also produces is a consequence of
# further training rather than of distillation.
DISTILL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("oof_d3_distill", "oof_m3_dldl_adaptive", "stage 3 against the undistilled ancestor"),
    ("oof_d2_distill", "oof_m3_dldl_adaptive", "stage 2 against the undistilled ancestor"),
    ("oof_d2_distill", "oof_c2_control", "teacher term against a compute-matched control"),
    ("oof_d3_distill", "oof_d2_distill", "stage 3 against stage 2"),
    ("oof_c2_control", "oof_m3_dldl_adaptive", "the control's own drift from further training"),
)

# The two registered pairs, under their out-of-fold directory names.
#
# `report_oof.md` prints "not available" for both of these. The cause is naming,
# not statistics: `aggregate_oof` writes `oof_<model>` directories, while
# SIGNIFICANCE_WHITELIST is keyed on the Protocol A cell ids, so
# `tables.comparison_section` looks up `M2_dldl_fixed` and finds nothing. The
# Protocol B paired bootstrap has therefore never been computed.
#
# It is computed here, and only here. Reporting it into the registered file would
# add a verdict to Chapter IV that Chapter IV does not currently make, and that is
# not a change this module is entitled to make on its own.
REGISTERED_PAIRS_OOF: tuple[tuple[str, str, str], ...] = (
    ("oof_m2_dldl_fixed", "oof_m1_scalar", "registered pair 1, Protocol B"),
    ("oof_m3_dldl_adaptive", "oof_m2_dldl_fixed", "registered pair 2, Protocol B"),
)

# A8, written before its runs exist. Two kinds of reading, and they are not
# interchangeable:
#
# * The first two repeat the registered comparisons *within* the reduced-data
#   arm. Same held-out samples, same folds, same seed, so each is a legitimate
#   paired reading -- of a comparison that is descriptive here, because ch03's
#   whitelist registers those two pairs at full training size and nowhere else.
# * The last three hold the formulation fixed and move the training size. Also
#   paired, and they are what says how much accuracy 75% of the training data
#   was worth to each formulation.
#
# What the group is actually asking -- whether the margin against the anchor is
# larger at 25% than at 100% -- is the difference between the first pair here and
# its counterpart in REGISTERED_PAIRS_OOF. Those two are trained on different
# data, so that difference has no paired test behind it and is read as two
# intervals side by side, never as a sixth row with a p-value.
TRAIN_FRACTION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("oof_a8_m2_dldl_fixed_f25", "oof_a8_m1_scalar_f25", "registered pair 1 at 25% training data"),
    (
        "oof_a8_m3_dldl_adaptive_f25",
        "oof_a8_m2_dldl_fixed_f25",
        "registered pair 2 at 25% training data",
    ),
    ("oof_a8_m1_scalar_f25", "oof_m1_scalar", "scalar anchor, 25% against 100%"),
    ("oof_a8_m2_dldl_fixed_f25", "oof_m2_dldl_fixed", "fixed width, 25% against 100%"),
    ("oof_a8_m3_dldl_adaptive_f25", "oof_m3_dldl_adaptive", "learned width, 25% against 100%"),
    # A8 at 50% (a8_train_fraction_f50.yaml), appended before its runs exist.
    # Same two kinds of row, plus a third: each formulation at 25% against itself
    # at 50%. Those are paired on held-out images and, because the draw is a
    # prefix of one ordering, nested on training images as well.
    ("oof_a8_m2_dldl_fixed_f50", "oof_a8_m1_scalar_f50", "registered pair 1 at 50% training data"),
    (
        "oof_a8_m3_dldl_adaptive_f50",
        "oof_a8_m2_dldl_fixed_f50",
        "registered pair 2 at 50% training data",
    ),
    ("oof_a8_m1_scalar_f50", "oof_m1_scalar", "scalar anchor, 50% against 100%"),
    ("oof_a8_m2_dldl_fixed_f50", "oof_m2_dldl_fixed", "fixed width, 50% against 100%"),
    ("oof_a8_m3_dldl_adaptive_f50", "oof_m3_dldl_adaptive", "learned width, 50% against 100%"),
    ("oof_a8_m1_scalar_f25", "oof_a8_m1_scalar_f50", "scalar anchor, 25% against 50%"),
    ("oof_a8_m2_dldl_fixed_f25", "oof_a8_m2_dldl_fixed_f50", "fixed width, 25% against 50%"),
    ("oof_a8_m3_dldl_adaptive_f25", "oof_a8_m3_dldl_adaptive_f50", "learned width, 25% against 50%"),
)


# M4, the warped age axis (F0021 under Protocol A, F0022 out of fold).
#
# Three arms and two readings, and the second is what makes the first mean
# anything. `M4_geo` against `M4_ref` says whether reparametrising the age axis
# changed the estimator. `M4_ctl` against `M4_ref` says what a monotone stretch
# of the same magnitude and a different shape would have done, using no features
# at all -- so an effect that appears in both belongs to non-uniform grids rather
# than to the geometry. The third pair reads the two warps against each other
# directly.
#
# The primary outcome is not any of these MAE contrasts: it is interval coverage
# per age group, which `figures.coverage_gap_figure` draws and the width tables
# below carry. These pairs are here so the point estimates are computed on the
# same paired footing as everything else in this file.
WARP_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("M4_geo", "M4_ref", "warped axis against the uniform grid, Protocol A"),
    ("M4_ctl", "M4_ref", "the feature-free control against the same reference"),
    ("M4_geo", "M4_ctl", "geometry against a stretch of equal magnitude"),
)

WARP_PAIRS_OOF: tuple[tuple[str, str, str], ...] = (
    ("oof_m4_geo", "oof_m4_ref", "warped axis against the uniform grid, out of fold"),
    ("oof_m4_ctl", "oof_m4_ref", "the feature-free control against the same reference"),
    ("oof_m4_geo", "oof_m4_ctl", "geometry against a stretch of equal magnitude"),
)


@dataclass(frozen=True, slots=True)
class ExploratoryComparison:
    """One paired reading. Deliberately has no ``verdict`` attribute."""

    test_id: str
    baseline_id: str
    note: str
    n: int
    delta_mae: float
    ci: ConfidenceInterval
    wilcoxon_statistic: float
    wilcoxon_p: float
    mcnemar_p: float
    mcnemar_test_only: int
    mcnemar_baseline_only: int
    mde_years: float = 0.14

    @property
    def tests_agree(self) -> bool:
        """ch03:1628 -- the bootstrap and the Wilcoxon test read the same way."""
        return self.ci.excludes_zero == (self.wilcoxon_p < 0.05)

    def as_row(self) -> dict[str, Any]:
        return {
            "test": self.test_id,
            "baseline": self.baseline_id,
            "n": self.n,
            "delta_mae": self.delta_mae,
            "ci_low": self.ci.low,
            "ci_high": self.ci.high,
            "ci_excludes_zero": self.ci.excludes_zero,
            "wilcoxon_p": self.wilcoxon_p,
            "mcnemar_p": self.mcnemar_p,
            "tests_agree": self.tests_agree,
            "reading": reading(self.delta_mae, self.ci, self.mde_years),
        }


def reading(delta: float, ci: ConfidenceInterval, mde_years: float) -> str:
    """How a delta reads, in language an exploratory cell has earned.

    Four cases, and the third is the one this whole design has to get right. At
    n = 5202 the interval is narrow enough to exclude zero on a difference far
    smaller than the readability threshold. ch04:184 refuses to retune that
    threshold for the larger sample -- "menyesuaikannya setelah hasil terlihat
    sama saja dengan memindahkan syarat kelulusan" -- so the honest report is that
    the difference is real and too small to read, stated as one sentence rather
    than split into a significant-looking half and a footnote.
    """
    resolved = ci.excludes_zero
    readable = abs(delta) >= mde_years
    direction = "downward" if delta < 0 else "upward"

    if resolved and readable:
        return f"resolved, and shifts {direction} past the {mde_years:g} y threshold"
    if resolved and not readable:
        return (
            f"resolved statistically but below the pre-specified {mde_years:g} y "
            "readability threshold"
        )
    if readable:
        return f"shifts {direction} past the threshold, but the interval spans zero"
    return "not resolved, and below the threshold"


# --------------------------------------------------------------------------
# Pairing
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Paired:
    """Two runs aligned image by image."""

    ids: tuple[str, ...]
    actual: tuple[float, ...]
    test_errors: tuple[float, ...]
    baseline_errors: tuple[float, ...]


def align_on_ids(test: RunResult, baseline: RunResult) -> Paired:
    """Match rows by image id, keeping the age column for the bucket read.

    ``tables._align`` does the same matching but returns only the two error
    columns, and the per-age-group delta needs the age as well. Same rule, same
    failure mode named the same way: no shared ids means no paired statistic.
    """
    baseline_by_id = {r.id: r.abs_err for r in baseline.rows}
    shared = [(r.id, r.a, r.abs_err, baseline_by_id[r.id]) for r in test.rows if r.id in baseline_by_id]
    if not shared:
        raise ValueError(
            f"{test.id} and {baseline.id} share no image ids; a paired comparison "
            "requires both models evaluated on the same samples"
        )
    shared.sort(key=lambda item: item[0])
    return Paired(
        ids=tuple(i for i, _, _, _ in shared),
        actual=tuple(a for _, a, _, _ in shared),
        test_errors=tuple(t for _, _, t, _ in shared),
        baseline_errors=tuple(b for _, _, _, b in shared),
    )


# --------------------------------------------------------------------------
# McNemar on the tolerance metric
# --------------------------------------------------------------------------


def mcnemar_exact(
    test_errors: Sequence[float],
    baseline_errors: Sequence[float],
    *,
    tolerance: float = 5.0,
) -> tuple[float, int, int]:
    """Exact McNemar on ``|e| <= tolerance``; returns ``(p, b, c)``.

    CS@k is a paired binary outcome, and the concordant pairs -- the images both
    models get right, or both get wrong -- carry no information about which model
    changed. Only the discordant counts do, so the null is that a disagreement is
    equally likely to fall either way and the test is a two-sided binomial on
    ``b`` successes out of ``b + c`` at p = 0.5. The exact form is used rather
    than the chi-square approximation because the discordant count can be small
    even when n is large.

    ``b`` counts images the test model gets within tolerance and the baseline does
    not; ``c`` is the reverse. Reported alongside p, because the direction of the
    trade is the part MAE cannot show: a change that fixes eighty predictions and
    breaks seventy-five is a different finding from one that fixes five and breaks
    none, and both can produce the same mean.
    """
    if len(test_errors) != len(baseline_errors):
        raise ValueError("McNemar requires paired samples of equal length")

    b = sum(1 for t, u in zip(test_errors, baseline_errors, strict=True) if t <= tolerance < u)
    c = sum(1 for t, u in zip(test_errors, baseline_errors, strict=True) if u <= tolerance < t)

    discordant = b + c
    if discordant == 0:
        return 1.0, b, c

    try:
        from scipy.stats import binomtest

        return float(binomtest(b, discordant, 0.5, alternative="two-sided").pvalue), b, c
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        return _binomial_two_sided(b, discordant), b, c


def _binomial_two_sided(successes: int, trials: int) -> float:
    """Two-sided exact binomial at p = 0.5, by the symmetry of the distribution."""
    tail = min(successes, trials - successes)
    total = sum(math.comb(trials, k) for k in range(tail + 1))
    return min(1.0, 2.0 * total / (2.0**trials))


# --------------------------------------------------------------------------
# One comparison
# --------------------------------------------------------------------------


def compare_exploratory(
    test: RunResult,
    baseline: RunResult,
    cfg: EvalConfig,
    *,
    note: str = "",
) -> ExploratoryComparison:
    """All three paired tests on one pair, at the registered bootstrap settings."""
    paired = align_on_ids(test, baseline)

    ci = paired_bootstrap(
        paired.test_errors,
        paired.baseline_errors,
        n_resamples=cfg.bootstrap_n,
        level=cfg.ci_level,
        seed=cfg.bootstrap_seed,
    )
    statistic, p_value = wilcoxon_signed_rank(paired.test_errors, paired.baseline_errors)
    mcnemar_p, b, c = mcnemar_exact(
        paired.test_errors, paired.baseline_errors, tolerance=_cs_tolerance(cfg)
    )

    return ExploratoryComparison(
        test_id=test.id,
        baseline_id=baseline.id,
        note=note,
        n=len(paired.ids),
        delta_mae=ci.estimate,
        ci=ci,
        wilcoxon_statistic=statistic,
        wilcoxon_p=p_value,
        mcnemar_p=mcnemar_p,
        mcnemar_test_only=b,
        mcnemar_baseline_only=c,
        mde_years=cfg.mde_years,
    )


def _cs_tolerance(cfg: EvalConfig) -> float:
    """The 5-year tolerance if it is configured, else the largest one that is."""
    return 5.0 if 5.0 in cfg.tolerance_years else max(cfg.tolerance_years)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def _fmt(value: float, digits: int = 4) -> str:
    return "n/a" if value != value else f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h).replace("|", r"\|") for h in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |")
    return "\n".join(lines)


def comparison_table(
    comparisons: Sequence[ExploratoryComparison], cfg: EvalConfig, *, caption: str = ""
) -> str:
    """Every paired reading, with the two registered tests and McNemar side by side.

    ``caption`` is a parameter rather than a constant because the two tables this
    renders are exploratory for different reasons. The distillation pairs are
    outside the whitelist and can never carry a verdict. The registered pairs
    could -- they are the two ch03 authorises -- but not from here: Chapter IV
    states its verdicts on Protocol A by the pre-registered rule, and one caption
    covering both cases would have to be wrong about one of them.
    """
    if not comparisons:
        return "No comparable pairs under this directory."

    rows = []
    for item in comparisons:
        rows.append(
            [
                f"{item.test_id} vs {item.baseline_id}",
                item.n,
                f"{item.delta_mae:+.4f}",
                f"[{_fmt(item.ci.low)}, {_fmt(item.ci.high)}]",
                _fmt(item.wilcoxon_p, 4),
                f"{_fmt(item.mcnemar_p, 4)} ({item.mcnemar_test_only}/{item.mcnemar_baseline_only})",
                "yes" if item.tests_agree else "NO",
                reading(item.delta_mae, item.ci, cfg.mde_years),
            ]
        )

    headers = [
        "comparison",
        "n",
        "dMAE",
        "95% CI",
        "Wilcoxon p",
        f"McNemar p (CS@{_cs_tolerance(cfg):g} b/c)",
        "tests agree",
        "reading",
    ]
    return "\n".join(
        [
            _table(headers, rows),
            "",
            caption or _DEFAULT_CAPTION,
            "",
            "`b/c` are the discordant counts -- images the first model brings inside the "
            f"{_cs_tolerance(cfg):g}-year tolerance and the second does not, and the reverse. "
            "A `NO` in the agreement column means the paired bootstrap and the Wilcoxon test "
            "read differently, which ch03:1628 treats as a reading that is not strong.",
        ]
    )


_DEFAULT_CAPTION = (
    "No significance verdict attaches to any row: none of these pairs is pre-registered "
    "(ch03:1637-1640), and the appendix reports them as directions for further work rather "
    "than as claims of this study."
)

_REGISTERED_CAPTION = (
    "These two pairs are the ones ch03:1637-1640 authorises, so a verdict is available to "
    "them in principle -- but not from this file. Chapter IV states the registered verdicts "
    "on Protocol A, and ch03:1661 forbids Protocol B from cancelling them quietly, so these "
    "rows are reported as the robustness read the protocol was registered to provide and "
    "nothing is concluded from them here."
)


def width_gate(runs: dict[str, RunResult], cell_ids: Sequence[str], cfg: EvalConfig, sigma_max: float) -> str:
    """Whether the learned width is still alive in each distilled stage.

    This is a precondition, not a diagnostic, and it is printed above the deltas
    for the same reason ch03 prints the saturation fraction above the width
    correlations. The reference implementation's failing variant collapsed sigma
    onto its initialisation at std 0.0000 while its MAE stayed plausible, so a
    table of deltas read on its own would have shown nothing wrong. If the
    standard deviation here is near zero the adaptive width has stopped carrying
    information, the arm is no longer the model class it is being compared
    against, and the rows below it are not a result.
    """
    rows = []
    for cell_id in cell_ids:
        run = runs.get(cell_id)
        if run is None or not run.has_width:
            continue
        sigmas = [r.sigma for r in run.rows if r.sigma == r.sigma]
        if not sigmas:
            continue
        n = len(sigmas)
        mean = sum(sigmas) / n
        std = math.sqrt(sum((s - mean) ** 2 for s in sigmas) / n)
        rows.append(
            [
                cell_id,
                _fmt(mean, 4),
                _fmt(std, 4),
                _fmt(saturation_fraction(sigmas, sigma_max, tolerance=cfg.saturation_tol), 3),
                "COLLAPSED" if std < _WIDTH_COLLAPSE_STD else "varies",
            ]
        )

    if not rows:
        return "No cell under this directory predicts a width."

    return "\n".join(
        [
            _table(["cell", "sigma mean", "sigma std", "saturated frac", "status"], rows),
            "",
            f"`COLLAPSED` marks a standard deviation below {_WIDTH_COLLAPSE_STD:g}: the width "
            "has stopped varying between images and no longer distinguishes them, so every "
            "width-conditioned reading below loses its meaning and the arm has stopped being "
            "the model class it is measured against.",
        ]
    )


# The threshold is a floor on "still varying at all", not a quality bar. The
# reference implementation's collapsed runs reported std 0.0000-0.0003 while its
# healthy ones reported 0.5-0.8, so anything in between is already a failure.
_WIDTH_COLLAPSE_STD = 0.05


def bucket_delta_table(
    runs: dict[str, RunResult],
    pairs: Sequence[tuple[str, str, str]],
    cfg: EvalConfig,
) -> str:
    """Per-age-group dMAE. Descriptive, and the tails are the point.

    An aggregate mean can hold still while the model trades the crowded middle of
    the age distribution against the sparse tails, which is the pattern the
    reference implementation's own sweeps kept finding. The decade groups are the
    registered ones (ch03:1475), so the grouping is not chosen here either.
    """
    labels = [bucket_label(low, high) for low, high in cfg.buckets]
    rows = []
    for test_id, baseline_id, _ in pairs:
        if test_id not in runs or baseline_id not in runs:
            continue
        paired = align_on_ids(runs[test_id], runs[baseline_id])

        cells = [f"{test_id} vs {baseline_id}"]
        for low, high in cfg.buckets:
            # The pairing is per image, so the delta is taken inside the bucket
            # over the same images for both models rather than between two
            # separately computed bucket means.
            selected = [
                t - b
                for age, t, b in zip(
                    paired.actual, paired.test_errors, paired.baseline_errors, strict=True
                )
                if in_bucket(age, low, high)
            ]
            cells.append(
                f"{sum(selected) / len(selected):+.3f} (n={len(selected)})" if selected else "n/a"
            )
        rows.append(cells)

    if not rows:
        return "No comparable pairs under this directory."
    return "\n".join(
        [
            _table(["comparison", *labels], rows),
            "",
            "Signed differences in years; negative is a smaller error for the first cell. "
            f"Read against the {cfg.mde_years:g}-year threshold, descriptively and with no "
            "verdict attached.",
        ]
    )


def fold_sign_table(
    fold_runs: dict[str, RunResult], pairs: Sequence[tuple[str, str, str]]
) -> str:
    """The same delta computed per fold, as five paired observations.

    A pooled out-of-fold delta is one number over five separately trained models,
    and one fold that moved a long way can carry it. Recomputing the delta within
    each fold and counting how many agree in sign is a coarse robustness read that
    needs no extra runs. Five out of five agreeing is p = 0.031 two-sided under a
    fair-coin null -- worth stating, and worth stating as an exploratory sign test
    rather than as a sixth instrument.
    """
    rows = []
    for test_id, baseline_id, _ in pairs:
        test_cells = _fold_cells(fold_runs, test_id)
        base_cells = _fold_cells(fold_runs, baseline_id)
        folds = sorted(set(test_cells) & set(base_cells))
        if not folds:
            continue

        deltas = []
        for fold in folds:
            paired = align_on_ids(fold_runs[test_cells[fold]], fold_runs[base_cells[fold]])
            test_mae = sum(paired.test_errors) / len(paired.test_errors)
            base_mae = sum(paired.baseline_errors) / len(paired.baseline_errors)
            deltas.append(test_mae - base_mae)

        negative = sum(1 for d in deltas if d < 0)
        rows.append(
            [
                f"{_strip_oof(test_id)} vs {_strip_oof(baseline_id)}",
                len(deltas),
                " ".join(f"{d:+.3f}" for d in deltas),
                f"{negative}/{len(deltas)} negative",
            ]
        )

    if not rows:
        return "No per-fold cells under this directory for these pairs."
    return "\n".join(
        [
            _table(["comparison", "folds", "per-fold dMAE", "sign"], rows),
            "",
            "Each fold is a separately trained pair, so agreement in sign across all five "
            "is the part a single pooled number cannot show. Exploratory: a sign count is "
            "not one of the registered tests.",
        ]
    )


def _strip_oof(cell_id: str) -> str:
    return cell_id[4:] if cell_id.startswith("oof_") else cell_id


def _fold_cells(fold_runs: dict[str, RunResult], oof_id: str) -> dict[int, str]:
    """The per-fold run directories behind an out-of-fold cell, by fold number.

    Looked up in a **separately loaded** map, because under Protocol B the
    held-out fold is materialised as ``test`` and each fold writes
    ``predictions_test.csv``; only the concatenation carries
    ``predictions_oof.csv``. Searching the out-of-fold map for fold directories
    finds nothing and reports it as "no per-fold cells", which is a directory
    layout being misread as an absence of runs.
    """
    prefix = f"{_strip_oof(oof_id)}_fold"
    found: dict[int, str] = {}
    for cell_id in fold_runs:
        if not cell_id.startswith(prefix):
            continue
        suffix = cell_id[len(prefix) :]
        if suffix.isdigit():
            found[int(suffix)] = cell_id
    return found


def fold_match_section(fold_runs: dict[str, RunResult], runs_dir: str | Path) -> str:
    """The precondition for every paired number in this file (ch03:282).

    Reported rather than raised, following :func:`panocnn.eval.oof.verify_fold_match`:
    ch03:1654 defines what to do when it fails -- report the comparison as unpaired
    and say why -- so the caller needs the answer, not an exception. Every table
    below assumes it passed, and says so here rather than nowhere.
    """
    cells_by_model: dict[str, list[str]] = {}
    for test_id, baseline_id, _ in (*DISTILL_PAIRS, *REGISTERED_PAIRS_OOF, *TRAIN_FRACTION_PAIRS):
        for cell_id in (test_id, baseline_id):
            folds = _fold_cells(fold_runs, cell_id)
            if folds:
                cells_by_model[_strip_oof(cell_id)] = [folds[f] for f in sorted(folds)]

    if len(cells_by_model) < 2:
        return (
            "Fewer than two models have per-fold run directories here, so fold matching "
            "has nothing to compare. The paired readings below are unverified."
        )

    match = verify_fold_match(runs_dir, cells_by_model)
    return match.explain()


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def _metrics_table(runs: dict[str, RunResult], cell_ids: Sequence[str], cfg: EvalConfig) -> str:
    rows = []
    for cell_id in cell_ids:
        run = runs.get(cell_id)
        if run is None:
            continue
        metrics = point_metrics(
            [r.a for r in run.rows], [r.a_hat for r in run.rows], tolerances=cfg.tolerance_years
        )
        rows.append(
            [
                cell_id,
                metrics.n,
                _fmt(metrics.mae),
                _fmt(metrics.rmse),
                _fmt(metrics.r2),
                f"{metrics.signed_error:+.4f}",
                _fmt(metrics.tolerance.get(5.0, math.nan), 3),
            ]
        )
    if not rows:
        return "None of the expected cells has a prediction table here."
    return _table(["cell", "n", "MAE", "RMSE", "R2", "signed", "CS@5"], rows)


def build_exploratory_report(
    runs_dir: str | Path,
    cfg: EvalConfig,
    *,
    subset: str = "oof",
    sigma_max: float = 5.0,
    pairs: Sequence[tuple[str, str, str]] = DISTILL_PAIRS,
    registered_pairs: Sequence[tuple[str, str, str]] = REGISTERED_PAIRS_OOF,
    fraction_pairs: Sequence[tuple[str, str, str]] = TRAIN_FRACTION_PAIRS,
    warp_pairs: Sequence[tuple[str, str, str]] | None = None,
) -> str:
    """The Lampiran G report, assembled from persisted per-sample tables only."""
    runs = load_runs(runs_dir, subset=subset)
    if not runs:
        raise FileNotFoundError(
            f"no predictions_{subset}.csv under {runs_dir}; assemble the out-of-fold sets "
            "with `panocnn aggregate-oof` first"
        )

    # Under Protocol B each fold writes `predictions_test.csv` and only the
    # concatenation writes `predictions_oof.csv`, so the per-fold cells are not
    # in `runs` and have to be loaded on their own subset.
    fold_runs = runs if subset == "test" else load_runs(runs_dir, subset="test")

    # The warp pairs are named per protocol, so the default follows the subset
    # rather than making every caller state it.
    if warp_pairs is None:
        warp_pairs = WARP_PAIRS if subset == "test" else WARP_PAIRS_OOF

    available = [p for p in pairs if p[0] in runs and p[1] in runs]
    available_registered = [p for p in registered_pairs if p[0] in runs and p[1] in runs]
    available_fraction = [p for p in fraction_pairs if p[0] in runs and p[1] in runs]
    available_warp = [p for p in warp_pairs if p[0] in runs and p[1] in runs]

    cells = _ordered_unique(
        [
            cell
            for pair in (
                *available,
                *available_registered,
                *available_fraction,
                *available_warp,
            )
            for cell in pair[:2]
        ]
    )

    comparisons = [compare_exploratory(runs[t], runs[b], cfg, note=note) for t, b, note in available]
    registered = [
        compare_exploratory(runs[t], runs[b], cfg, note=note) for t, b, note in available_registered
    ]
    fractions = [
        compare_exploratory(runs[t], runs[b], cfg, note=note) for t, b, note in available_fraction
    ]
    warps = [
        compare_exploratory(runs[t], runs[b], cfg, note=note) for t, b, note in available_warp
    ]

    sections = [
        f"# Post-registration comparisons ({subset} subset)",
        "",
        "Everything in this file sits outside the design registered in Chapter III. "
        "It carries no significance verdict, and it is reported as a direction for "
        "further work rather than as a claim of this study -- the framing Lampiran F "
        "already uses for the post-hoc checks. The tests are the registered ones at "
        f"the registered settings (B = {cfg.bootstrap_n}, level {cfg.ci_level:g}, seed "
        f"{cfg.bootstrap_seed}), because measuring an exploratory arm with a weaker "
        "instrument than the body's would make the two unreadable against each other.",
        "",
        "## Pairing precondition",
        "",
        fold_match_section(fold_runs, runs_dir),
        "",
        "## Width gate",
        "",
        "Read this before the deltas. An arm whose learned width has stopped varying "
        "is not the model class it is being compared against, whatever its MAE says.",
        "",
        width_gate(runs, cells, cfg, sigma_max),
        "",
        "## Point metrics",
        "",
        _metrics_table(runs, cells, cfg),
        "",
        "## Distillation comparisons (exploratory)",
        "",
        comparison_table(comparisons, cfg),
        "",
        "## Per-age-group differences (exploratory)",
        "",
        bucket_delta_table(runs, available, cfg),
        "",
        "## Per-fold sign check (exploratory)",
        "",
        # The registered pairs are included here as well as the distillation ones.
        # A pooled delta that flips sign between protocols is exactly the case a
        # per-fold sign count speaks to, and the count costs nothing: the fold
        # tables are already loaded and already certified as matched.
        fold_sign_table(
            fold_runs,
            [*available, *available_registered, *available_fraction, *available_warp],
        ),
        "",
    ]

    sections += [
        "## Training-set size (A8, exploratory)",
        "",
        "Two kinds of row, and they answer different questions. The `registered pair` "
        "rows repeat the registered comparisons inside one reduced-data arm (25% or 50%); "
        "the `against` rows hold the formulation fixed and move the training size. Every "
        "row is paired on the same out-of-fold samples under the same folds and seed, so "
        "each interval is valid on its own. What the group asks -- whether the margin "
        "against the scalar anchor changes with training size -- is the *difference* "
        "between a registered-pair row at one fraction and its counterpart at another "
        "(100% is in the section below), and that difference is not paired: the arms "
        "trained on different images. Read the intervals side by side. There is "
        "deliberately no row for it.",
        "",
        comparison_table(fractions, cfg)
        if fractions
        else "No out-of-fold set for any reduced-training-size arm.",
        "",
        "## Registered pairs under Protocol B",
        "",
        "The two comparisons registered at ch03:1637-1640, computed on the out-of-fold "
        "pool. `reports/report_oof.md` prints these as *not available*: `aggregate-oof` "
        "writes `oof_<model>` directories while the whitelist is keyed on the Protocol A "
        "cell ids, so the lookup finds nothing and the Protocol B paired bootstrap has "
        "never been computed. It is computed here and nowhere else. Chapter IV states "
        "its verdicts on Protocol A by the pre-registered rule (ch03:1661), and moving "
        "these numbers into the body is an editorial decision this file does not make.",
        "",
        comparison_table(registered, cfg, caption=_REGISTERED_CAPTION)
        if registered
        else "No out-of-fold set for either registered pair.",
        "",
    ]

    sections += [
        "## Warped age axis (M4, exploratory)",
        "",
        "Three arms and a rule for reading them. `M4_geo` reparametrises the age axis "
        "by arc length through the pooled feature space; `M4_ctl` bends the axis by the "
        "same L2 distance from the identity with a shape chosen from no features at all; "
        "`M4_ref` is the same configuration on a grid uniform in years. So a shift that "
        "`M4_ctl` reproduces belongs to non-uniform grids, and only a shift it does not "
        "reproduce belongs to the geometry.",
        "",
        "These are point-accuracy contrasts, and they are not the reading this group was "
        "registered for. The first outcome is interval coverage per age group, which the "
        "width table above carries and `coverage_gap_warp` draws: the campaign found an "
        "interval too narrow in the oldest group and too wide in the youngest, and the "
        "question is whether a width held constant in the warped coordinate flattens "
        "that. An MAE that does not move is a valid result here and does not weaken it.",
        "",
        comparison_table(warps, cfg)
        if warps
        else "No prediction table for any warped-axis arm.",
        "",
        "### Per-age-group differences",
        "",
        bucket_delta_table(runs, available_warp, cfg)
        if available_warp
        else "No warped-axis arm to difference.",
        "",
    ]

    return "\n".join(sections)


def _ordered_unique(values: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen
