"""Prediction heads and the sigma branch.

Registered rather than hard-wired: a future formulation (ordinal, quantile,
conformal-aware) is a new ``@HEADS.register`` plus a YAML file, with no edit to
the model, the loss dispatch, or the training loop.

Every factory takes the typed config object. There is no ``cfg -> kwargs``
transcription layer, which is where the previous codebase kept a third copy of
every default.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..config import ModelConfig, SigmaConfig
from ..losses.targets import centers_for, expectation, spread
from ..utils import Registry

__all__ = [
    "HEADS",
    "DistributionHead",
    "ScalarHead",
    "SigmaBranch",
    "build_head",
    "build_sigma_branch",
    "sigma_branch_parameter_count",
]

HEADS: Registry = Registry("head")


def _mlp(
    in_dim: int, hidden: int, depth: int, dropout: float, norm: str, out_dim: int
) -> nn.Sequential:
    """``depth`` hidden blocks, then a linear projection.

    ``depth`` counts *hidden* layers, consistently for the distribution head and
    the sigma branch. That reading is what reproduces the sigma branch's stated
    size (ch03:1020): two 128-unit hidden layers on a 2048-d feature plus one
    output unit is 278,913 parameters.

    LayerNorm rather than BatchNorm because the per-process batch is 16, small
    enough that batch statistics would be noisy (ch03:669, ch03:689).
    """
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(current, hidden))
        if norm == "layernorm":
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.GELU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current = hidden
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class DistributionHead(nn.Module):
    """K logits over ordered age bins, plus everything derived from them."""

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        head = cfg.head
        self.num_bins = cfg.bins.num_bins
        self.mlp = _mlp(in_dim, head.hidden, head.depth, head.dropout, head.norm, self.num_bins)
        # In years, and evenly spaced only when no warp is active. Everything the
        # head derives -- age_pred, spread -- therefore stays in years whatever
        # coordinate the target was built in.
        self.register_buffer("centers", centers_for(cfg.bins), persistent=False)

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        logits = self.mlp(pooled)
        # softmax in float32: at K=401 the per-bin mass is small enough that fp16
        # discards the tail, and the tail is the shape signal the loss reads.
        probs = torch.softmax(logits.float(), dim=-1)
        mean = expectation(probs, self.centers)
        return {
            "logits": logits,
            "probs": probs,
            "age_pred": mean,
            # Mandatory at evaluation (ch03:1509), so it is produced here rather
            # than left to the caller to remember.
            "spread": spread(probs, self.centers, mean),
        }


class ScalarHead(nn.Module):
    """One sigmoid-bounded unit mapped onto the age range (ch03:702)."""

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        head = cfg.head
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.mlp = _mlp(in_dim, head.hidden, head.depth, head.dropout, head.norm, 1)

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        normalised = torch.sigmoid(self.mlp(pooled).squeeze(-1))
        return {
            "age_pred": self.age_min + self.age_span * normalised,
            "age_norm": normalised,
        }


class SigmaBranch(nn.Module):
    """Per-image target width, ``sigma = min + (max - min) * sigmoid(g(z))``.

    Reads the same pooled feature as the distribution head, so enabling it costs
    one small MLP and no second backbone pass (ch03:706).

    Construction and initialisation happen exactly once, before training; only
    the mapping runs per image. ch03:1018 makes a point of that distinction,
    because calling the branch inside the batch loop can otherwise read as
    re-initialising the bias on every image.
    """

    def __init__(self, in_dim: int, cfg: SigmaConfig) -> None:
        super().__init__()
        self.sigma_min = cfg.min
        self.sigma_span = cfg.max - cfg.min
        self.mlp = _mlp(in_dim, cfg.hidden, cfg.depth, cfg.dropout, "none", 1)
        self._init_output_layer(cfg)

    def _init_output_layer(self, cfg: SigmaConfig) -> None:
        """Xavier with gain 0.01, bias ``ln(v0 / (1 - v0))`` (ch03:596-601).

        The small gain keeps the pre-activation close to the bias, so a fresh
        model predicts ``cfg.init`` for every image. Starting at the fixed-width
        model's sigma is what lets a later change in sigma be read as learning
        rather than as a different starting point.
        """
        final = self.mlp[-1]
        assert isinstance(final, nn.Linear)
        nn.init.xavier_uniform_(final.weight, gain=0.01)
        nn.init.constant_(final.bias, cfg.bias_init)

    def forward(self, pooled: Tensor) -> Tensor:
        v = torch.sigmoid(self.mlp(pooled).squeeze(-1))
        return self.sigma_min + self.sigma_span * v


@HEADS.register("distribution")
def _build_distribution_head(in_dim: int, cfg: ModelConfig) -> nn.Module:
    return DistributionHead(in_dim, cfg)


@HEADS.register("scalar")
def _build_scalar_head(in_dim: int, cfg: ModelConfig) -> nn.Module:
    return ScalarHead(in_dim, cfg)


def build_head(in_dim: int, cfg: ModelConfig) -> nn.Module:
    """Instantiate the head named by ``cfg.head.kind``."""
    return HEADS.get(cfg.head.kind)(in_dim, cfg)


def build_sigma_branch(in_dim: int, cfg: SigmaConfig) -> SigmaBranch:
    return SigmaBranch(in_dim, cfg)


def sigma_branch_parameter_count(in_dim: int, cfg: SigmaConfig) -> int:
    """Closed-form parameter count, so a test can check the module independently."""
    total = 0
    current = in_dim
    for _ in range(cfg.depth):
        total += current * cfg.hidden + cfg.hidden
        current = cfg.hidden
    return total + current + 1


def expected_bias_init(cfg: SigmaConfig) -> float:
    v0 = (cfg.init - cfg.min) / (cfg.max - cfg.min)
    return math.log(v0 / (1.0 - v0))
