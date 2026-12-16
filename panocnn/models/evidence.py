"""Tooth evidence pooled in log space under an explicit age prior (N2).

N1's branch (:mod:`panocnn.models.patches`) reduces the tooth tiles to one vector, adds it
to the whole-image feature and is supervised by the image-level age alone. Here every tooth
is an expert over the K age bins. Each expert is supervised with the image's age on its own
(:class:`panocnn.losses.objectives.EvidenceFusionLoss`), and the experts are pooled by adding
log evidence::

    log p(a_k | image) = log pi(a_k) + g(a_k) + beta * kappa(T) * sum_{t present} l_t(a_k)
                         + sum_{t absent} eta_t(a_k) - log Z

    kappa(T) = 1 / (1 + (T - 1) * r),   r in [0, 1]

``pi`` is the training age distribution on the bin grid, a fixed buffer. ``g`` is the
whole-image evidence, the distribution head's logits. ``l_t`` is the evidence of the tile at
position ``t``. ``eta_t`` is what the unavailability of position ``t`` says about age.
``r`` discounts teeth that repeat one another: ``r = 0`` adds the teeth as independent given
age, ``r = 1`` averages them, so that reading more teeth adds nothing.

A fresh model is the whole-image head under the prior: the experts' output layer and the
missingness knots start at zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import timm
import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..data.dataset import IMAGENET_MEAN, IMAGENET_STD
from ..data.patches import NUM_POSITIONS
from ..losses.targets import centers_for

__all__ = [
    "ToothEvidence",
    "age_log_prior",
    "design_effect",
    "pool_evidence",
    "precision_weighted_mean",
    "prior_shift",
]

# AdamW moves a parameter by about the learning rate per step whatever its gradient, so the
# two scalars and the missingness knots are stored divided by this gain (as U1's curve is).
SCALAR_GAIN = 10.0
LOG_GAIN_RANGE = (-4.0, 4.0)


def age_log_prior(
    ages: Sequence[float], centers: Tensor, *, bandwidth: float, floor: float
) -> Tensor:
    """``log pi`` on the bin grid from the training ages, shape ``(K,)``, float32.

    Each age contributes a Gaussian of width ``bandwidth`` renormalised over the grid, which is
    how :func:`panocnn.losses.targets.gaussian_target` treats the boundary. At
    ``bandwidth = model.sigma.value`` this is the mean training target, the distribution a
    head with no evidence is pulled to by ``KL(q || p)``. The uniform floor keeps ``log pi``
    finite at ages the training subset does not hold.
    """
    values = torch.as_tensor(list(ages), dtype=torch.float64)
    if values.numel() == 0:
        raise ValueError("the age prior needs at least one training age")
    grid = centers.detach().to(torch.float64).cpu()
    kernel = torch.exp(-0.5 * ((grid.unsqueeze(0) - values.unsqueeze(1)) / bandwidth) ** 2)
    kernel = kernel / kernel.sum(dim=1, keepdim=True).clamp_min(1e-300)
    density = (1.0 - floor) * kernel.mean(dim=0) + floor / grid.numel()
    return torch.log(density).to(torch.float32)


def design_effect(count: Tensor, dependence: Tensor | float) -> Tensor:
    """``1 + (T - 1) r``: how many teeth one independent tooth is worth, per image."""
    return 1.0 + (count - 1.0).clamp_min(0.0) * dependence


def pool_evidence(
    log_prior: Tensor,
    whole: Tensor,
    tooth: Tensor,
    mask: Tensor,
    missing: Tensor,
    dependence: Tensor | float,
    gain: Tensor | float,
) -> Tensor:
    """Pooled logits ``(B, K)``: prior, whole-image evidence, discounted teeth, missingness.

    ``whole (B, K)``, ``tooth (B, P, K)``, ``mask (B, P)``, ``missing (P, K)``. Float32,
    outside autocast. Every term is defined up to a constant per row, which the softmax
    removes. Rows of ``tooth`` at absent positions are not read.
    """
    present = mask.to(whole.dtype)
    effect = design_effect(present.sum(dim=1), dependence)
    teeth = (gain / effect).unsqueeze(-1) * (tooth * present.unsqueeze(-1)).sum(dim=1)
    absent = torch.einsum("bp,pk->bk", 1.0 - present, missing)
    return log_prior + whole + teeth + absent


def _knot_basis(centers: Tensor, knots: int, age_min: float, age_max: float) -> Tensor:
    """``(K, knots)`` linear-interpolation weights of each bin centre between even knots."""
    step = (age_max - age_min) / (knots - 1)
    position = ((centers.double() - age_min) / step).clamp(0.0, float(knots - 1))
    index = position.floor().long().clamp(0, knots - 2)
    fraction = position - index.to(position.dtype)
    basis = torch.zeros(centers.numel(), knots, dtype=torch.float64)
    rows = torch.arange(centers.numel())
    basis[rows, index] = 1.0 - fraction
    basis[rows, index + 1] += fraction
    return basis.float()


class ToothEvidence(nn.Module):
    """``(global logits, tiles, mask) -> pooled posterior and each expert's own posterior``."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        patches, evidence, bins = cfg.patches, cfg.evidence, cfg.bins
        self.num_bins = bins.num_bins
        self.learned = evidence.dependence == "learned"
        # Forked, so the global generator is where the whole-image arm of the seed has it.
        with torch.random.fork_rng(devices=[]):
            self.encoder = timm.create_model(
                patches.encoder, pretrained=patches.pretrained, num_classes=0, global_pool="avg"
            )
            self.project = nn.Sequential(
                nn.Linear(self.encoder.num_features, patches.embed_dim),
                nn.LayerNorm(patches.embed_dim),
            )
            self.position = nn.Parameter(torch.zeros(NUM_POSITIONS, patches.embed_dim))
            nn.init.trunc_normal_(self.position, std=0.02)
            self.expert = nn.Sequential(
                nn.Linear(patches.embed_dim, evidence.hidden), nn.GELU(),
                nn.Dropout(evidence.dropout), nn.Linear(evidence.hidden, self.num_bins),
            )
        # Flat evidence at the start: a fresh model is the whole-image head under the prior.
        nn.init.zeros_(self.expert[-1].weight)
        nn.init.zeros_(self.expert[-1].bias)

        init = evidence.dependence_init
        if self.learned:
            self.dependence = nn.Parameter(torch.tensor(math.log(init / (1.0 - init)) / SCALAR_GAIN))
        else:
            self.register_buffer("dependence", torch.tensor(float(init)))
        self.log_gain = nn.Parameter(torch.zeros(()))

        centers = centers_for(bins)
        self.register_buffer("centers", centers, persistent=False)
        if evidence.missing_knots:
            self.missing = nn.Parameter(torch.zeros(NUM_POSITIONS, evidence.missing_knots))
            self.register_buffer(
                "knot_basis",
                _knot_basis(centers, evidence.missing_knots, bins.age_min, bins.age_max),
                persistent=False,
            )
        else:
            self.missing = None
        # Persistent: prediction rebuilds the model from its config and loads the weights,
        # and the prior has to come back with them. Uniform until the trainer sets it.
        self.register_buffer("log_prior", torch.full((self.num_bins,), -math.log(self.num_bins)))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    # -- parts -----------------------------------------------------------

    def set_age_prior(self, log_prior: Tensor) -> None:
        if log_prior.shape != self.log_prior.shape or not bool(torch.isfinite(log_prior).all()):
            raise ValueError("the age prior must be a finite vector over the bin grid")
        with torch.no_grad():
            self.log_prior.copy_(torch.log_softmax(log_prior.float(), dim=0))

    def dependence_value(self) -> Tensor:
        if self.learned:
            return torch.sigmoid(SCALAR_GAIN * self.dependence.float())
        return self.dependence.float()

    def gain_value(self) -> Tensor:
        low, high = LOG_GAIN_RANGE
        return (SCALAR_GAIN * self.log_gain.float()).clamp(low, high).exp()

    def missing_evidence(self) -> Tensor:
        """``eta``, shape ``(P, K)``, each row centred; zeros when the term is switched off."""
        if self.missing is None:
            return self.centers.new_zeros(NUM_POSITIONS, self.num_bins)
        eta = SCALAR_GAIN * self.missing.float() @ self.knot_basis.t()
        return eta - eta.mean(dim=-1, keepdim=True)

    def _encode(self, tiles: Tensor) -> Tensor:
        pixels = tiles.float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
        return self.project(self.encoder((pixels - self.mean) / self.std))

    # -- the pooled posterior ---------------------------------------------

    def forward(self, global_logits: Tensor, tiles: Tensor, mask: Tensor) -> dict[str, Tensor]:
        """``global_logits (B, K)``, ``tiles (B, P, H, W)`` uint8, ``mask (B, P)`` bool."""
        batch, positions = mask.shape
        if positions != NUM_POSITIONS or global_logits.shape != (batch, self.num_bins):
            raise ValueError("unexpected evidence input shapes")

        if bool(mask.any()):
            tokens = self._encode(tiles[mask]) + self.position.expand(batch, -1, -1)[mask]
            valid, touched = self.expert(tokens), None
        else:
            # DDP needs every parameter in the graph, so one blank tile keeps it whole.
            token = self._encode(tiles[:1, 0]) + self.position[:1]
            valid, touched = None, 0.0 * self.expert(token).float().sum()

        # float32 from here: a softmax over hundreds of bins loses its tail in fp16.
        with torch.autocast(device_type=global_logits.device.type, enabled=False):
            whole = global_logits.float()
            whole = whole - whole.mean(dim=-1, keepdim=True)
            tooth = whole.new_zeros(batch, positions, self.num_bins)
            if valid is not None:
                valid = valid.float()
                valid = valid - valid.mean(dim=-1, keepdim=True)
                tooth = tooth.masked_scatter(mask.unsqueeze(-1).expand_as(tooth), valid)
            else:
                tooth = tooth + touched

            count = mask.to(whole.dtype).sum(dim=1)
            dependence, gain = self.dependence_value(), self.gain_value()
            effect = design_effect(count, dependence)
            missing = self.missing_evidence()
            prior = self.log_prior.float()

            fused = pool_evidence(prior, whole, tooth, mask, missing, dependence, gain)
            teeth_only = pool_evidence(prior, torch.zeros_like(whole), tooth, mask, missing,
                                       dependence, gain)
            log_probs = torch.log_softmax(fused, dim=-1)
            probs = log_probs.exp()
            mean = (probs * self.centers).sum(dim=-1)
            variance = (probs * (self.centers - mean.unsqueeze(-1)) ** 2).sum(dim=-1)

            # Each expert under the prior alone: what it is supervised on, and what it reads.
            global_log_probs = torch.log_softmax(prior + whole, dim=-1)
            tooth_log_probs = torch.log_softmax(prior + tooth, dim=-1)
            with torch.no_grad():
                teeth_age = (torch.softmax(teeth_only, dim=-1) * self.centers).sum(dim=-1)
                global_age = (global_log_probs.exp() * self.centers).sum(dim=-1)

        return {
            "logits": fused,
            "probs": probs,
            "age_pred": mean,
            "spread": torch.sqrt(variance.clamp_min(0.0)),
            "evidence_global_log_probs": global_log_probs,
            "evidence_tooth_log_probs": tooth_log_probs,
            "evidence_tooth_mask": mask,
            "evidence_global_age": global_age,
            "evidence_teeth_age": teeth_age,
            "evidence_dependence": dependence.detach(),
            "evidence_gain": gain.detach(),
            "evidence_effective_teeth": (count / effect).detach(),
        }


# -- readings made from saved posteriors; no training ---------------------------------


def precision_weighted_mean(log_probs: Tensor, mask: Tensor, centers: Tensor, power: float) -> Tensor:
    """XAS's rule (Vila-Blanco et al., 2022) on these experts: ``sum_t w_t mu_t``.

    ``w_t`` is proportional to ``1 / (sigma_t^2)^power`` over the present teeth. A convex
    combination of expert means, the comparator the pooled posterior is read against.
    Images with no tile return NaN.
    """
    probs = log_probs.float().exp()
    mean = (probs * centers).sum(dim=-1)
    variance = (probs * (centers - mean.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-6)
    weight = variance.pow(-power) * mask.to(variance.dtype)
    total = weight.sum(dim=1)
    return torch.where(total > 0, (weight * mean).sum(dim=1) / total.clamp_min(1e-30),
                       torch.full_like(total, float("nan")))


def prior_shift(log_probs: Tensor, log_prior_train: Tensor, log_prior_target: Tensor) -> Tensor:
    """``p_target(a | x)`` proportional to ``p(a | x) * pi_target(a) / pi_train(a)``.

    Valid only where ``p(x | a)`` is the same in the two populations and the pooled posterior
    is calibrated. A sensitivity reading, never a default.
    """
    return torch.log_softmax(log_probs.float() + log_prior_target.float() - log_prior_train.float(), dim=-1)
