"""Inferential statistics: bootstrap intervals, paired tests, and correlations.

ch03:1536-1548 requires these routines to be implemented and verified *before*
the main reporting runs, which is why this module is a milestone gate rather
than a reporting detail.

Two things here are easy to get subtly wrong, and both are what the tests pin:

* **The paired bootstrap resamples indices once per replicate**, then evaluates
  both models on that same index set. Resampling each model separately would
  destroy the pairing, inflate the width of the difference interval, and turn a
  real difference into "no difference" -- the exact error the design is built to
  avoid.
* **Partial correlation is the primary uncertainty statistic.** sigma correlating
  with absolute error proves little on its own, because both track age. What
  carries the claim is the correlation that survives partialling age out. The
  failure mode to detect is a high raw correlation collapsing to ~0 once age is
  controlled.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ConfidenceInterval",
    "PairedComparison",
    "CorrelationResult",
    "bootstrap_ci",
    "bootstrap_indexed_ci",
    "paired_bootstrap",
    "wilcoxon_signed_rank",
    "pearson",
    "spearman",
    "partial_correlation",
    "saturation_fraction",
    "mean",
]

# Pinned rather than left to the library default, and recorded in the report:
# ch03 asks for the two-sided test, and ties are dropped (Wilcoxon's original
# treatment) so a run of exact zeros cannot manufacture significance.
WILCOXON_ZERO_METHOD = "wilcox"
WILCOXON_ALTERNATIVE = "two-sided"


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    estimate: float
    low: float
    high: float
    level: float
    n_resamples: int

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.estimate:.4f} [{self.low:.4f}, {self.high:.4f}]"


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """One model against another on the same samples."""

    n: int
    delta: float
    ci: ConfidenceInterval
    wilcoxon_statistic: float
    wilcoxon_p: float
    zero_method: str = WILCOXON_ZERO_METHOD
    alternative: str = WILCOXON_ALTERNATIVE


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    pearson: float
    spearman: float
    n: int


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = mean,
    *,
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 20260808,
) -> ConfidenceInterval:
    """Percentile bootstrap interval for any statistic of one sample."""
    n = len(values)
    if n == 0:
        return ConfidenceInterval(math.nan, math.nan, math.nan, level, n_resamples)

    rng = random.Random(seed)
    estimates = []
    for _ in range(n_resamples):
        resample = [values[rng.randrange(n)] for _ in range(n)]
        estimates.append(statistic(resample))

    low, high = _percentiles(estimates, level)
    return ConfidenceInterval(statistic(values), low, high, level, n_resamples)


def bootstrap_indexed_ci(
    n: int,
    statistic: Callable[[Sequence[int]], float],
    *,
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 20260808,
) -> ConfidenceInterval:
    """Percentile interval for a statistic that needs whole rows, not one column.

    :func:`bootstrap_ci` resamples a single sequence of numbers, which covers MAE
    because MAE is a mean of per-sample errors. RMSE and R-squared are not: they
    need the actual and the predicted age together, and R-squared additionally
    needs the variance of the resampled actuals. ch03:1649 asks for an interval on
    each of those too, so the resampling has to happen at the row level.
    """
    if n == 0:
        return ConfidenceInterval(math.nan, math.nan, math.nan, level, n_resamples)

    rng = random.Random(seed)
    estimates = []
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        estimates.append(statistic(indices))

    low, high = _percentiles(estimates, level)
    return ConfidenceInterval(statistic(range(n)), low, high, level, n_resamples)


def paired_bootstrap(
    test_errors: Sequence[float],
    baseline_errors: Sequence[float],
    *,
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 20260808,
) -> ConfidenceInterval:
    """Interval for ``MAE(test) - MAE(baseline)`` under a shared resample.

    Indices are drawn **once per replicate** and both models are evaluated on
    that same set, so the per-sample correlation between the two models is
    preserved. Two independent resamples would widen this interval for no
    statistical reason.
    """
    n = len(test_errors)
    if n != len(baseline_errors):
        raise ValueError(
            f"paired comparison needs aligned samples: {n} test vs {len(baseline_errors)} baseline"
        )
    if n == 0:
        return ConfidenceInterval(math.nan, math.nan, math.nan, level, n_resamples)

    rng = random.Random(seed)
    deltas = []
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        test = sum(test_errors[i] for i in indices) / n
        baseline = sum(baseline_errors[i] for i in indices) / n
        deltas.append(test - baseline)

    low, high = _percentiles(deltas, level)
    observed = mean(test_errors) - mean(baseline_errors)
    return ConfidenceInterval(observed, low, high, level, n_resamples)


def _percentiles(values: Sequence[float], level: float) -> tuple[float, float]:
    ordered = sorted(values)
    tail = (1.0 - level) / 2.0
    return _quantile(ordered, tail), _quantile(ordered, 1.0 - tail)


def _quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        return math.nan
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


# --------------------------------------------------------------------------
# Wilcoxon signed-rank
# --------------------------------------------------------------------------


def wilcoxon_signed_rank(
    test_errors: Sequence[float],
    baseline_errors: Sequence[float],
) -> tuple[float, float]:
    """Two-sided Wilcoxon on ``d_i = |e_test| - |e_baseline|`` (ch03:1546).

    Works on ranks of ``|d|``, so it assumes nothing about the shape of the
    difference distribution -- which matters because age-estimation errors are
    long-tailed in the older groups.
    """
    if len(test_errors) != len(baseline_errors):
        raise ValueError("Wilcoxon requires paired samples of equal length")

    differences = [t - b for t, b in zip(test_errors, baseline_errors, strict=True)]
    non_zero = [d for d in differences if d != 0.0]
    if not non_zero:
        return math.nan, 1.0

    try:
        from scipy.stats import wilcoxon

        result = wilcoxon(
            non_zero,
            zero_method=WILCOXON_ZERO_METHOD,
            alternative=WILCOXON_ALTERNATIVE,
        )
        return float(result.statistic), float(result.pvalue)
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        return _wilcoxon_normal_approximation(non_zero)


def _wilcoxon_normal_approximation(differences: Sequence[float]) -> tuple[float, float]:
    """Fallback used only if scipy is unavailable; exact for large n."""
    ranks = _average_ranks([abs(d) for d in differences])
    positive = sum(r for d, r in zip(differences, ranks, strict=True) if d > 0)
    negative = sum(r for d, r in zip(differences, ranks, strict=True) if d < 0)

    statistic = min(positive, negative)
    n = len(differences)
    expected = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    if variance <= 0:
        return statistic, 1.0

    z = (statistic - expected) / math.sqrt(variance)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return statistic, min(1.0, p)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Ranks with ties averaged, as the signed-rank test requires."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for i in range(position, end + 1):
            ranks[order[i]] = average
        position = end + 1
    return ranks


# --------------------------------------------------------------------------
# Correlation
# --------------------------------------------------------------------------


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2 or n != len(y):
        return math.nan

    mx, my = mean(x), mean(y)
    dx = [a - mx for a in x]
    dy = [b - my for b in y]

    numerator = sum(a * b for a, b in zip(dx, dy, strict=True))
    denominator = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return numerator / denominator if denominator > 0 else math.nan


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation of the average ranks."""
    if len(x) < 2 or len(x) != len(y):
        return math.nan
    return pearson(_average_ranks(x), _average_ranks(y))


def partial_correlation(
    x: Sequence[float],
    y: Sequence[float],
    z: Sequence[float],
    *,
    method: Literal["pearson", "spearman"] = "pearson",
) -> float:
    """Correlation of x and y with z partialled out.

    The primary uncertainty statistic (ch03:1502-1534): sigma against absolute
    error, controlling for age. A high raw correlation that collapses here means
    sigma is tracking age rather than case difficulty.
    """
    if method == "spearman":
        x, y, z = _average_ranks(x), _average_ranks(y), _average_ranks(z)

    r_xy = pearson(x, y)
    r_xz = pearson(x, z)
    r_yz = pearson(y, z)

    denominator = math.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    if not math.isfinite(denominator) or denominator == 0:
        return math.nan
    return (r_xy - r_xz * r_yz) / denominator


def correlation_pair(x: Sequence[float], y: Sequence[float]) -> CorrelationResult:
    """Both coefficients, since ch03 requires every correlation reported twice."""
    return CorrelationResult(pearson=pearson(x, y), spearman=spearman(x, y), n=len(x))


# --------------------------------------------------------------------------
# Width saturation
# --------------------------------------------------------------------------


def saturation_fraction(
    sigmas: Sequence[float], sigma_max: float, *, tolerance: float = 0.1
) -> float:
    """Fraction of predictions piled against the upper bound (ch03:1533).

    ch03:1138-1174 predicts this will be high, because the configured
    lambda_sigma of 0.05 sits below the critical weight of roughly 0.083 at which
    the regulariser could hold sigma back. When the fraction is high, sigma is
    nearly constant and every correlation computed over it loses its meaning --
    which is why the reporting layer prints this number above those correlations
    rather than below them.
    """
    values = [s for s in sigmas if not math.isnan(s)]
    if not values:
        return math.nan
    return sum(1 for s in values if (sigma_max - s) < tolerance) / len(values)
