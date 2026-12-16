"""Point metrics and per-age-group error.

All of these read a persisted per-sample table, never a model. Aggregate metrics
hide the pattern that matters most here: the age distribution is right-skewed,
older adults are the least represented group, and their error is expected to be
the largest. ch03:1475 therefore makes per-bucket MAE mandatory alongside the
aggregate rather than optional.

Buckets are decades. The two oldest -- (50, 60] and (60, inf) -- are the
pre-registered secondary check for the resolution ablation (ch03:1404), chosen
before any results were seen so that the group cannot be picked after the fact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..config import EvalConfig

__all__ = [
    "PointMetrics",
    "BucketMetrics",
    "point_metrics",
    "bucket_metrics",
    "sex_metrics",
    "tolerance_accuracy",
    "bucket_label",
    "in_bucket",
]

Bucket = tuple[float | None, float | None]


@dataclass(frozen=True, slots=True)
class PointMetrics:
    """Aggregate error over one evaluation population."""

    n: int
    mae: float
    rmse: float
    r2: float
    signed_error: float
    tolerance: dict[float, float]

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "n": self.n,
            "mae": self.mae,
            "rmse": self.rmse,
            "r2": self.r2,
            "signed_error": self.signed_error,
        }
        row.update({f"cs@{k:g}": v for k, v in sorted(self.tolerance.items())})
        return row


@dataclass(frozen=True, slots=True)
class BucketMetrics:
    label: str
    low: float | None
    high: float | None
    n: int
    mae: float

    def as_row(self) -> dict[str, Any]:
        return {"bucket": self.label, "n": self.n, "mae": self.mae}


def bucket_label(low: float | None, high: float | None) -> str:
    if low is None:
        return f"<{high:g}"
    if high is None:
        return f"{low:g}+"
    return f"{low:g}-{high:g}"


def in_bucket(age: float, low: float | None, high: float | None) -> bool:
    """Half-open intervals ``[low, high)``, so no age falls in two buckets."""
    if low is not None and age < low:
        return False
    return not (high is not None and age >= high)


def point_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    tolerances: Sequence[float] = (1.0, 2.0, 3.0, 5.0, 10.0),
) -> PointMetrics:
    """MAE, RMSE, R-squared, mean signed error, and tolerance accuracy."""
    n = len(actual)
    if n == 0:
        return PointMetrics(0, math.nan, math.nan, math.nan, math.nan, dict.fromkeys(tolerances, math.nan))
    if n != len(predicted):
        raise ValueError(f"actual and predicted lengths differ: {n} != {len(predicted)}")

    errors = [p - a for a, p in zip(actual, predicted, strict=True)]
    absolute = [abs(e) for e in errors]

    mae = sum(absolute) / n
    ss_res = sum(e * e for e in errors)
    rmse = math.sqrt(ss_res / n)
    signed = sum(errors) / n

    mean_actual = sum(actual) / n
    ss_tot = sum((a - mean_actual) ** 2 for a in actual)
    # A population with no age variation has no variance to explain; reporting
    # R-squared as NaN is honest, reporting 0 or 1 would not be.
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan

    return PointMetrics(
        n=n,
        mae=mae,
        rmse=rmse,
        r2=r2,
        signed_error=signed,
        tolerance=tolerance_accuracy(absolute, tolerances),
    )


def tolerance_accuracy(
    absolute_errors: Sequence[float], tolerances: Sequence[float]
) -> dict[float, float]:
    """Fraction of predictions within k years, for each k (cumulative score)."""
    n = len(absolute_errors)
    if n == 0:
        return dict.fromkeys(tolerances, math.nan)
    return {k: sum(1 for e in absolute_errors if e <= k) / n for k in tolerances}


def bucket_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
    buckets: Sequence[Bucket],
) -> list[BucketMetrics]:
    """Per-age-group MAE. An empty bucket reports NaN rather than crashing."""
    results: list[BucketMetrics] = []
    for low, high in buckets:
        errors = [
            abs(p - a)
            for a, p in zip(actual, predicted, strict=True)
            if in_bucket(a, low, high)
        ]
        results.append(
            BucketMetrics(
                label=bucket_label(low, high),
                low=low,
                high=high,
                n=len(errors),
                mae=sum(errors) / len(errors) if errors else math.nan,
            )
        )
    return results


def sex_metrics(rows: Sequence[Any]) -> list[dict[str, Any]]:
    """MAE split by recorded sex.

    The dataset is 1.86 : 1 female to male (ch03:132), and ch03:146 keeps that
    imbalance as a stated limit on the claims rather than as something the design
    corrects. Reporting error by sex is what turns that from a caveat into a
    checked statement -- the column has always been in the prediction table.
    """
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(row.sex or "unknown", []).append(abs(row.a_hat - row.a))
    return [
        {"sex": sex, "n": len(errors), "mae": sum(errors) / len(errors)}
        for sex, errors in sorted(groups.items())
    ]


def evaluate_rows(rows: Sequence[Any], cfg: EvalConfig) -> dict[str, Any]:
    """Aggregate plus per-bucket metrics for a prediction table."""
    actual = [r.a for r in rows]
    predicted = [r.a_hat for r in rows]

    aggregate = point_metrics(actual, predicted, tolerances=cfg.tolerance_years)
    buckets = bucket_metrics(actual, predicted, cfg.buckets)

    return {
        "aggregate": aggregate.as_row(),
        "buckets": [b.as_row() for b in buckets],
        "oldest_buckets": [
            b.as_row() for b in buckets if (b.low, b.high) in cfg.oldest_buckets
        ],
        "sex": sex_metrics(rows),
    }
