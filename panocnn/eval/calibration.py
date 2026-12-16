"""Whether the predicted width can be read as an interval.

**This is not part of the registered campaign.** ch03:1582-1614 registers the
width diagnostics as correlations, and F0009 states the limit of that plainly: a
correlation shows ordering, not that a predicted width of 3.0 corresponds to any
particular error. Everything here is a post-hoc exploratory read, recorded as a
departure in ``experiments/deviations.md`` and reported without a verdict, like
every cell outside the two pre-registered pairs.

It exists because the thesis makes a claim the correlations do not reach.
ch01:18 builds the motivation on forensic practice reporting adult age as a range
with a confidence interval, and ch01:46 promises a tool that reports the width
alongside the estimate. An ordering result supports neither: an expert reading a
case needs to know what a width of 3.0 *means*, and that is a calibration
question.

Two readings, both computed from the ``s`` column that ``predict`` already
writes, so neither costs a GPU:

* **Coverage.** The share of cases whose absolute error falls inside ``z * s``.
  Under a well-calibrated Gaussian this lands near 68% at z = 1 and near 95% at
  z = 1.96. Coverage far below the nominal level means the interval is too
  narrow to be quoted; far above means it is too wide to be useful.
* **Reliability.** Cases sorted into deciles of ``s``, each decile's mean ``s``
  against the RMSE actually realised inside it. Perfect calibration puts the
  points on the identity line. This separates the two failure modes coverage
  alone conflates: a width that is uniformly mis-scaled, versus a width that
  does not track error at all.

Coverage is reported over the whole population **and** per age group, because a
model can hit 95% overall by being far too wide for children and far too narrow
for older adults -- the group whose intervals a forensic reader most needs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..config import EvalConfig
from .metrics import bucket_label, in_bucket

__all__ = [
    "NOMINAL_LEVELS",
    "CoverageResult",
    "ReliabilityBin",
    "coverage",
    "coverage_by_bucket",
    "reliability_curve",
    "calibration_report",
]

# z multipliers and the Gaussian coverage each implies. 1.96 is the level ch01:18
# cites from forensic practice; 1.0 and 2.0 bracket it so a miss can be read as
# mis-scaling rather than as a single number being off.
NOMINAL_LEVELS: tuple[tuple[float, float], ...] = (
    (1.0, 0.6827),
    (1.96, 0.9500),
    (2.0, 0.9545),
)


@dataclass(frozen=True, slots=True)
class CoverageResult:
    z: float
    nominal: float
    empirical: float
    n: int

    @property
    def gap(self) -> float:
        """Empirical minus nominal. Negative means the interval is too narrow."""
        return self.empirical - self.nominal

    def as_row(self) -> dict[str, Any]:
        return {
            "z": self.z,
            "nominal": self.nominal,
            "empirical": self.empirical,
            "gap": self.gap,
            "n": self.n,
        }


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One decile of predicted width."""

    index: int
    n: int
    mean_width: float
    realised_rmse: float

    @property
    def ratio(self) -> float:
        """Realised over predicted. One is calibrated, above one is overconfident."""
        return self.realised_rmse / self.mean_width if self.mean_width > 0 else math.nan

    def as_row(self) -> dict[str, Any]:
        return {
            "decile": self.index,
            "n": self.n,
            "mean_width": self.mean_width,
            "realised_rmse": self.realised_rmse,
            "ratio": self.ratio,
        }


def _usable(widths: Sequence[float], errors: Sequence[float]) -> list[tuple[float, float]]:
    """Pairs with a finite, positive width. A model with no width yields none."""
    return [
        (w, e)
        for w, e in zip(widths, errors, strict=True)
        if not math.isnan(w) and not math.isnan(e) and w > 0.0
    ]


def coverage(
    widths: Sequence[float],
    errors: Sequence[float],
    *,
    levels: Sequence[tuple[float, float]] = NOMINAL_LEVELS,
) -> list[CoverageResult]:
    """Share of absolute errors falling inside ``z * s``, for each z."""
    pairs = _usable(widths, errors)
    n = len(pairs)
    if n == 0:
        return [CoverageResult(z, nominal, math.nan, 0) for z, nominal in levels]

    return [
        CoverageResult(
            z=z,
            nominal=nominal,
            empirical=sum(1 for w, e in pairs if e <= z * w) / n,
            n=n,
        )
        for z, nominal in levels
    ]


def coverage_by_bucket(
    ages: Sequence[float],
    widths: Sequence[float],
    errors: Sequence[float],
    cfg: EvalConfig,
    *,
    z: float = 1.96,
) -> list[dict[str, Any]]:
    """Coverage per age group at one z.

    An aggregate figure can sit at the nominal level while being far too wide for
    children and far too narrow for older adults; those cancel. ch03:1554 makes
    the same argument for MAE, and it applies here for the same reason.
    """
    nominal = dict(NOMINAL_LEVELS).get(z, math.nan)
    rows: list[dict[str, Any]] = []

    for low, high in cfg.buckets:
        selected = [
            (w, e)
            for a, w, e in zip(ages, widths, errors, strict=True)
            if in_bucket(a, low, high) and not math.isnan(w) and w > 0.0
        ]
        empirical = (
            sum(1 for w, e in selected if e <= z * w) / len(selected) if selected else math.nan
        )
        rows.append(
            {
                "bucket": bucket_label(low, high),
                "n": len(selected),
                "z": z,
                "nominal": nominal,
                "empirical": empirical,
            }
        )
    return rows


def reliability_curve(
    widths: Sequence[float],
    errors: Sequence[float],
    *,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Predicted width against realised RMSE, over equal-count bins of width.

    Equal-count rather than equal-spaced: ch03:1138-1174 predicts the widths pile
    against the upper bound, and equal-spaced bins over a piled-up variable leave
    most of them empty while the last one holds everything.
    """
    pairs = sorted(_usable(widths, errors))
    n = len(pairs)
    if n == 0:
        return []

    n_bins = max(1, min(n_bins, n))
    bins: list[ReliabilityBin] = []
    for index in range(n_bins):
        start = index * n // n_bins
        end = (index + 1) * n // n_bins
        chunk = pairs[start:end]
        if not chunk:
            continue
        mean_width = sum(w for w, _ in chunk) / len(chunk)
        rmse = math.sqrt(sum(e * e for _, e in chunk) / len(chunk))
        bins.append(
            ReliabilityBin(index=index, n=len(chunk), mean_width=mean_width, realised_rmse=rmse)
        )
    return bins


def calibration_report(rows: Sequence[Any], cfg: EvalConfig) -> dict[str, Any]:
    """Every calibration reading for one prediction table.

    Uses ``s``, the spread of the predicted distribution, not ``sigma``. ``s`` is
    available for both distributional variants (ch03:1587), so the fixed-width and
    adaptive-width models can be read against each other here; ``sigma`` exists
    only under the adaptive variant.
    """
    widths = [r.s for r in rows]
    errors = [abs(r.a_hat - r.a) for r in rows]
    ages = [r.a for r in rows]

    if not _usable(widths, errors):
        return {"available": False, "reason": "no predicted spread in this table"}

    return {
        "available": True,
        "status": "exploratory_post_hoc",
        "width_column": "s",
        "coverage": [c.as_row() for c in coverage(widths, errors)],
        "coverage_by_bucket": coverage_by_bucket(ages, widths, errors, cfg),
        "reliability": [b.as_row() for b in reliability_curve(widths, errors)],
    }
