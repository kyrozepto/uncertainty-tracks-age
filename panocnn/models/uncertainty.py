"""Error-coupled, age-factorised uncertainty heads (U1, F0030).

Three read-out heads, each predicting a log Laplace scale ``ln b`` for the error
of the point estimate. The loss that trains them is
:class:`panocnn.losses.objectives.ErrorCoupledLoss`; the reasons for the
factorisation and the cross-fitted target are in
:class:`panocnn.config.UncertaintyConfig`.

``xfit`` and ``self`` are ``g(a_hat) + r(z)``: a piecewise-linear curve over the
predicted age plus a residual from the pooled feature. ``flat`` is one MLP for
``ln b``. The curve's knots are the only parameters that see age; the residual
MLP sees the image. Keeping the two apart is what lets a reading ask what the
image adds once age has been spent.

Nothing here draws from the global random generator. The residual MLPs are
initialised from a private generator and their output layers from zeros, so a
fresh model predicts the curve's initial scale for every image and the backbone,
head, data order and augmentation of a paired seed are those of the model
without the heads.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import ModelConfig

__all__ = ["AgeScaleCurve", "ResidualScale", "ErrorCoupledHeads", "HEAD_NAMES", "INIT_SCALE"]

HEAD_NAMES = ("xfit", "self", "flat")
# A Laplace scale in years is the expected absolute error; the campaign's MAE is
# about 2.5 y, so every head starts there and the curve moves from it.
INIT_SCALE = 2.5
# The curve's knots are stored divided by this gain. AdamW steps a parameter by
# about the learning rate whatever its gradient's size, so at the head's 1e-3 a
# log scale that has to travel from ln 2.5 to ln 7 would take a thousand steps;
# at gain 10 it takes about a hundred, a few epochs.
CURVE_GAIN = 10.0
# ln b is clipped to this range inside the heads: b from 0.02 to 150 years.
LOG_SCALE_RANGE = (-4.0, 5.0)


class AgeScaleCurve(nn.Module):
    """``g(a_hat)``: linear interpolation between ``knots`` evenly spaced ages."""

    def __init__(self, knots: int, age_min: float, age_max: float) -> None:
        super().__init__()
        self.age_min = float(age_min)
        self.step = (float(age_max) - float(age_min)) / (knots - 1)
        self.segments = knots - 1
        self.theta = nn.Parameter(torch.zeros(knots))

    @property
    def values(self) -> Tensor:
        return math.log(INIT_SCALE) + CURVE_GAIN * self.theta

    def forward(self, age: Tensor) -> Tensor:
        values = self.values
        position = ((age.float() - self.age_min) / self.step).clamp(0.0, float(self.segments))
        index = position.floor().long().clamp(0, self.segments - 1)
        fraction = position - index.to(position.dtype)
        return values[index] + fraction * (values[index + 1] - values[index])

    def roughness(self) -> Tensor:
        """Sum of squared second differences of the knot values."""
        values = self.values
        return ((values[2:] - 2.0 * values[1:-1] + values[:-2]) ** 2).sum()


def _uniform(shape: tuple[int, ...], bound: float, generator: torch.Generator) -> Tensor:
    return (torch.rand(shape, generator=generator) * 2.0 - 1.0) * bound


class ResidualScale(nn.Module):
    """LayerNorm, one hidden GELU layer, one output; output zeroed at construction."""

    def __init__(self, in_dim: int, hidden: int, *, bias: float, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        bound = 1.0 / math.sqrt(in_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.weight = nn.Parameter(_uniform((hidden, in_dim), bound, generator))
        self.bias = nn.Parameter(_uniform((hidden,), bound, generator))
        self.out_weight = nn.Parameter(torch.zeros(1, hidden))
        self.out_bias = nn.Parameter(torch.full((1,), float(bias)))

    def forward(self, features: Tensor) -> Tensor:
        hidden = F.gelu(F.linear(self.norm(features.float()), self.weight, self.bias))
        return F.linear(hidden, self.out_weight, self.out_bias).squeeze(-1)


class ErrorCoupledHeads(nn.Module):
    """``pooled, a_hat -> {unc_<head>_age, unc_<head>_res, unc_flat, unc_roughness}``."""

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        unc, bins = cfg.uncertainty, cfg.bins
        self.detach = unc.detach
        self.curves = nn.ModuleDict({
            name: AgeScaleCurve(unc.knots, bins.age_min, bins.age_max) for name in ("xfit", "self")
        })
        self.residuals = nn.ModuleDict({
            "xfit": ResidualScale(in_dim, unc.hidden, bias=0.0, seed=1),
            "self": ResidualScale(in_dim, unc.hidden, bias=0.0, seed=2),
            "flat": ResidualScale(in_dim, unc.hidden, bias=math.log(INIT_SCALE), seed=3),
        })

    def forward(self, pooled: Tensor, age_pred: Tensor) -> dict[str, Tensor]:
        age = age_pred.detach().float()
        frozen = pooled.detach()
        # Only the method's own residual may reach the backbone, and only when asked;
        # the control and the ablation stay read-outs either way.
        method_input = frozen if self.detach else pooled
        low, high = LOG_SCALE_RANGE
        out = {
            "unc_xfit_age": self.curves["xfit"](age),
            "unc_xfit_res": self.residuals["xfit"](method_input),
            "unc_self_age": self.curves["self"](age),
            "unc_self_res": self.residuals["self"](frozen),
            "unc_flat": self.residuals["flat"](frozen).clamp(low, high),
        }
        for name in ("xfit", "self"):
            out[f"unc_{name}_age"] = out[f"unc_{name}_age"].clamp(low, high)
            out[f"unc_{name}_res"] = out[f"unc_{name}_res"].clamp(low - high, high - low)
        out["unc_roughness"] = sum(curve.roughness() for curve in self.curves.values())
        return out
