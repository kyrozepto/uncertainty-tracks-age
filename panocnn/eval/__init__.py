"""Prediction, metrics, and inferential statistics.

Everything here reads a persisted per-sample table rather than a model, so every
number in the thesis can be recomputed without re-running inference.
"""

from .metrics import PointMetrics, bucket_metrics, point_metrics, tolerance_accuracy
from .predict import PredictionRow, predict, read_predictions, write_predictions
from .stats import (
    ConfidenceInterval,
    bootstrap_ci,
    paired_bootstrap,
    partial_correlation,
    pearson,
    saturation_fraction,
    spearman,
    wilcoxon_signed_rank,
)

__all__ = [
    "ConfidenceInterval",
    "PointMetrics",
    "PredictionRow",
    "bootstrap_ci",
    "bucket_metrics",
    "paired_bootstrap",
    "partial_correlation",
    "pearson",
    "point_metrics",
    "predict",
    "read_predictions",
    "saturation_fraction",
    "spearman",
    "tolerance_accuracy",
    "wilcoxon_signed_rank",
    "write_predictions",
]
