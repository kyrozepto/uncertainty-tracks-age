"""Per-case forensic ambiguity heads and exact discrete CRPS primitives (U2, F0046).

Two architectural solutions to the residual-blindness and representation-collapse
mechanisms documented in F0030 and F0042:

* :class:`SextantEvidenceModule` (``kind='seda_crps'``) reads the backbone's last
  spatial feature map directly (no external tooth detector), pools six exact
  mirror-symmetric dental sextants (upper/lower arch x right-posterior, anterior,
  left-posterior) via learned flip-equivariant spatial attention, predicts a
  discrete age distribution and reliability weight per sextant, applies stochastic
  sextant dropout during training to prevent co-adaptation, and fuses the sextant
  mixture with the holistic distribution head via a flip-invariant learned gate.
  In a single forward pass it emits an exact analytical decomposition of ambiguity:
  intra-sextant spread (aleatoric fuzziness), inter-sextant spread (anatomical
  conflict), Jensen-Shannon divergence, leave-one-sextant-out occlusion sensitivity,
  left-right and upper-lower arch asymmetries, effective sextant count, Bowley
  quantile skewness, and P(age < 18 | x).

* :class:`FaithfulAsymModule` (``kind='faithful_asym'``) sits beside a faithful
  ``ScalarHead`` trained with L1 in years. It reads gradient-scaled backbone
  features (so ambiguity gradients shape the representation without hijacking
  point accuracy) and detached ``age_pred``, emitting two-piece asymmetric Laplace
  scales ``(b_low, b_high)`` and seven strictly non-crossing quantiles
  ``(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)``.

Every module is built inside a forked random state so paired seeds keep the
backbone and primary head initialization identical to the reference cell.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import ModelConfig
from ..losses.targets import centers_for, expectation, spread

__all__ = [
    "ASYM_QUANTILE_LEVELS",
    "SEXTANT_NAMES",
    "SEXTANT_TYPE_IDS",
    "bin_edges_torch",
    "crps_discrete_torch",
    "cdf_quantiles_torch",
    "cdf_at_threshold_torch",
    "scale_grad",
    "sextant_slices",
    "FaithfulAsymModule",
    "SextantEvidenceModule",
]

# Six clinical dental sextants ordered left-to-right across the OPG image:
# Upper arch: Right Posterior (0), Anterior (1), Left Posterior (2)
# Lower arch: Right Posterior (3), Anterior (4), Left Posterior (5)
SEXTANT_NAMES: tuple[str, ...] = (
    "upper_right_post",
    "upper_anterior",
    "upper_left_post",
    "lower_right_post",
    "lower_anterior",
    "lower_left_post",
)

# Flip-invariant anatomical types: left and right posteriors share one type embedding
# in each arch, so horizontal mirroring permutes sextants (0 <-> 2, 3 <-> 5) without
# changing any learned parameter or any summary statistic.
SEXTANT_TYPE_IDS: tuple[int, ...] = (0, 1, 0, 2, 3, 2)

# Strictly ordered quantile levels predicted by FaithfulAsymModule.
ASYM_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


# --------------------------------------------------------------------------
# Exact differentiable discrete CRPS and piecewise-linear CDF utilities
# --------------------------------------------------------------------------


def crps_discrete_torch(probs: Tensor, centers: Tensor, ages: Tensor) -> Tensor:
    """Exact differentiable discrete CRPS per distribution, in years.

    ``CRPS(p, a) = E_p|X - a| - 0.5 * E_{p,p}|X - X'|``, where
    ``0.5 * E|X - X'| = sum_{k=0}^{K-2} F_k (1 - F_k) (c_{k+1} - c_k)``.
    Accepts ``probs`` of shape ``(..., K)`` and ``ages`` broadcastable to
    ``probs.shape[:-1]``; returns shape ``probs.shape[:-1]`` in float32.
    """
    with torch.autocast(device_type=probs.device.type, enabled=False):
        p = probs.float()
        c = centers.to(device=p.device, dtype=torch.float32)
        a = ages.to(device=p.device, dtype=torch.float32).unsqueeze(-1)
        to_label = (p * (c - a).abs()).sum(dim=-1)
        cdf = torch.cumsum(p, dim=-1)[..., :-1].clamp(0.0, 1.0)
        dc = c[1:] - c[:-1]
        energy_half = (cdf * (1.0 - cdf) * dc).sum(dim=-1)
        return (to_label - energy_half).clamp_min(0.0)


def bin_edges_torch(centers: Tensor) -> Tensor:
    """K + 1 bin edges matching :func:`panocnn.eval.distributional.bin_edges`."""
    c = centers.float()
    mids = 0.5 * (c[1:] + c[:-1])
    low = (c[0] - (mids[0] - c[0])).unsqueeze(0)
    high = (c[-1] + (c[-1] - mids[-1])).unsqueeze(0)
    return torch.cat([low, mids, high], dim=0)


def cdf_quantiles_torch(probs: Tensor, centers: Tensor, levels: Sequence[float]) -> Tensor:
    """Piecewise-linear CDF quantiles of shape ``(B, len(levels))`` in float32."""
    with torch.autocast(device_type=probs.device.type, enabled=False):
        p = probs.float()
        edges = bin_edges_torch(centers.to(device=p.device, dtype=torch.float32))
        bsz = p.shape[0]
        zeros = torch.zeros((bsz, 1), device=p.device, dtype=torch.float32)
        cdf = torch.cat([zeros, torch.cumsum(p, dim=-1)], dim=-1)
        cdf[..., -1] = 1.0
        rows = torch.arange(bsz, device=p.device)
        out = []
        max_j = edges.shape[0] - 1
        for q in levels:
            j = (cdf < float(q)).sum(dim=-1).clamp(1, max_j)
            lo_c = cdf[rows, j - 1]
            hi_c = cdf[rows, j]
            denom = (hi_c - lo_c).clamp_min(1e-12)
            frac = torch.where(hi_c > lo_c, (float(q) - lo_c) / denom, torch.zeros_like(lo_c))
            frac = frac.clamp(0.0, 1.0)
            out.append(edges[j - 1] + frac * (edges[j] - edges[j - 1]))
        return torch.stack(out, dim=-1)


def cdf_at_threshold_torch(probs: Tensor, centers: Tensor, threshold: float = 18.0) -> Tensor:
    """``F(threshold)`` under the piecewise-linear CDF, shape ``(B,)`` in float32."""
    with torch.autocast(device_type=probs.device.type, enabled=False):
        p = probs.float()
        edges = bin_edges_torch(centers.to(device=p.device, dtype=torch.float32))
        bsz = p.shape[0]
        zeros = torch.zeros((bsz, 1), device=p.device, dtype=torch.float32)
        cdf = torch.cat([zeros, torch.cumsum(p, dim=-1)], dim=-1)
        t = torch.tensor(float(threshold), device=p.device, dtype=torch.float32)
        if threshold < float(edges[0]):
            return torch.zeros(bsz, device=p.device, dtype=torch.float32)
        if threshold >= float(edges[-1]):
            return torch.ones(bsz, device=p.device, dtype=torch.float32)
        idx = int(torch.searchsorted(edges, t, right=True).item()) - 1
        idx = max(0, min(idx, edges.shape[0] - 2))
        frac = ((t - edges[idx]) / (edges[idx + 1] - edges[idx]).clamp_min(1e-12)).clamp(0.0, 1.0)
        return (cdf[:, idx] + frac * p[:, idx]).clamp(0.0, 1.0)


# --------------------------------------------------------------------------
# Gradient scaling for faithful heteroscedastic representation learning
# --------------------------------------------------------------------------


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, scale: float) -> Tensor:  # type: ignore[override]
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return grad_output * ctx.scale, None


def scale_grad(x: Tensor, scale: float) -> Tensor:
    """Identity in forward; multiplies backward gradient by ``scale``."""
    if scale <= 0.0:
        return x.detach()
    if scale == 1.0:
        return x
    return _GradScale.apply(x, scale)


# --------------------------------------------------------------------------
# Faithful Asymmetric Heteroscedastic + Non-Crossing Quantile Module
# --------------------------------------------------------------------------


class FaithfulAsymModule(nn.Module):
    """Two-piece asymmetric Laplace scale + non-crossing 7-quantile head.

    Reads gradient-scaled pooled backbone features and detached ``age_pred``.
    Because ``age_pred`` is detached, the uncertainty and quantile losses never
    pull the scalar age prediction toward high-variance regimes (Stirn et al.
    2023), while ``backbone_grad_scale > 0`` lets ambiguity supervision shape the
    backbone's features so tooth-count and occlusion cues are not discarded.
    """

    def __init__(self, feature_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        amb = cfg.ambiguity
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.grad_scale = amb.backbone_grad_scale
        self.log_min = math.log(amb.min_scale)
        self.log_max = math.log(amb.max_scale)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261127)
            self.trunk = nn.Sequential(
                nn.Linear(feature_dim + 1, amb.hidden),
                nn.LayerNorm(amb.hidden),
                nn.GELU(),
                nn.Dropout(amb.dropout),
                nn.Linear(amb.hidden, amb.hidden),
                nn.LayerNorm(amb.hidden),
                nn.GELU(),
                nn.Dropout(amb.dropout),
            )
            self.scale_head = nn.Linear(amb.hidden, 2)
            self.quantile_head = nn.Linear(amb.hidden, len(ASYM_QUANTILE_LEVELS))

            # Initialise scale around 2.5 years with tiny weights so gradients flow from step 0.
            init_b = min(max(2.5, amb.min_scale * 1.25), amb.max_scale * 0.8)
            frac = (math.log(init_b) - self.log_min) / (self.log_max - self.log_min)
            bias_val = math.log(frac / (1.0 - frac))
            nn.init.xavier_uniform_(self.scale_head.weight, gain=0.01)
            nn.init.constant_(self.scale_head.bias, bias_val)

            # Initialise quantiles symmetrically around age_pred with sensible spreads.
            nn.init.xavier_uniform_(self.quantile_head.weight, gain=0.01)
            # Raw indices: (d05, d10, d25, delta50, u75, u90, u95)
            # softplus(1.0) ~= 1.31 y -> initial gaps ~1.3y between adjacent levels.
            init_q_bias = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
            with torch.no_grad():
                self.quantile_head.bias.copy_(init_q_bias)

    def forward(self, pooled: Tensor, age_pred: Tensor) -> dict[str, Tensor]:
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            anchor = age_pred.detach().float()
            a_norm = ((anchor - self.age_min) / self.age_span).clamp(0.0, 1.0).unsqueeze(-1)
            feat = scale_grad(pooled.float(), self.grad_scale)
            h = self.trunk(torch.cat([feat, a_norm], dim=-1))

            raw_scale = self.scale_head(h)
            span = self.log_max - self.log_min
            log_b_low = self.log_min + span * torch.sigmoid(raw_scale[:, 0])
            log_b_high = self.log_min + span * torch.sigmoid(raw_scale[:, 1])
            b_low = torch.exp(log_b_low)
            b_high = torch.exp(log_b_high)
            b_mean = 0.5 * (b_low + b_high)
            b_skew = (b_high - b_low) / (b_high + b_low).clamp_min(1e-6)

            raw_q = self.quantile_head(h)
            q50 = anchor + raw_q[:, 3]
            d25 = F.softplus(raw_q[:, 2]) + 1e-3
            d10 = F.softplus(raw_q[:, 1]) + 1e-3
            d05 = F.softplus(raw_q[:, 0]) + 1e-3
            u75 = F.softplus(raw_q[:, 4]) + 1e-3
            u90 = F.softplus(raw_q[:, 5]) + 1e-3
            u95 = F.softplus(raw_q[:, 6]) + 1e-3

            q25 = q50 - d25
            q10 = q25 - d10
            q05 = q10 - d05
            q75 = q50 + u75
            q90 = q75 + u90
            q95 = q90 + u95
            quantiles = torch.stack([q05, q10, q25, q50, q75, q90, q95], dim=-1)

            iqr90 = (q95 - q05).clamp_min(1e-6)
            q_skew = (q95 + q05 - 2.0 * q50) / iqr90

            return {
                "spread": b_mean,
                "asym_log_b_low": log_b_low,
                "asym_log_b_high": log_b_high,
                "asym_b_low": b_low,
                "asym_b_high": b_high,
                "asym_scale": b_mean,
                "asym_skew": b_skew,
                "asym_quantiles": quantiles,
                "asym_q05": q05,
                "asym_q10": q10,
                "asym_q25": q25,
                "asym_q50": q50,
                "asym_q75": q75,
                "asym_q90": q90,
                "asym_q95": q95,
                "asym_iqr90": iqr90,
                "asym_qskew": q_skew,
            }


# --------------------------------------------------------------------------
# Spatial Sextant Evidence-Decomposition CRPS Module (SEDA-CRPS)
# --------------------------------------------------------------------------


def sextant_slices(height: int, width: int, overlap: float = 0.12) -> tuple[tuple[slice, slice], ...]:
    """Six mirror-symmetric ``(row_slice, col_slice)`` boxes over ``(H_f, W_f)``.

    Guarantees exact horizontal mirror symmetry: flipping the spatial map along
    width maps column 0 (right posterior) onto column 2 (left posterior) pixel for
    pixel, and maps column 1 (anterior) onto itself.
    """
    if height < 2 or width < 3:
        raise ValueError(f"sextant pooling needs H_f >= 2 and W_f >= 3, got ({height}, {width})")
    h_half = (height + 1) // 2
    h_ov = int(round(height * overlap))
    y_upper = slice(0, min(height, max(1, h_half + h_ov)))
    y_lower = slice(max(0, min(height - 1, height - h_half - h_ov)), height)

    w_post = max(1, min(width, int(round(width * (1.0 / 3.0 + overlap)))))
    w_ant_margin = max(0, min((width - 1) // 2, int(round(width * (1.0 / 3.0 - overlap)))))
    x_right = slice(0, w_post)
    x_ant = slice(w_ant_margin, width - w_ant_margin)
    x_left = slice(width - w_post, width)

    return (
        (y_upper, x_right),
        (y_upper, x_ant),
        (y_upper, x_left),
        (y_lower, x_right),
        (y_lower, x_ant),
        (y_lower, x_left),
    )


class SextantEvidenceModule(nn.Module):
    """Spatial Sextant Evidence-Decomposition CRPS (SEDA-CRPS).

    Pools six anatomical dental sextants from the backbone feature map without an
    external tooth detector, predicts per-sextant age distributions and reliability
    weights, fuses with the holistic distribution head, and emits exact analytical
    uncertainty decomposition statistics in a single forward pass.
    """

    TYPE_DIM = 32

    def __init__(self, feature_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        amb = cfg.ambiguity
        self.num_bins = cfg.bins.num_bins
        self.overlap = amb.sextant_overlap
        self.sextant_dropout_p = amb.sextant_dropout_p
        self.register_buffer("centers", centers_for(cfg.bins), persistent=False)
        self.register_buffer(
            "type_ids", torch.tensor(SEXTANT_TYPE_IDS, dtype=torch.long), persistent=False
        )

        attn_dim = max(32, min(amb.hidden // 2, feature_dim))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261128)
            # Pointwise 1x1 attention scorer: strictly equivariant to horizontal flip.
            self.attn_scorer = nn.Sequential(
                nn.Conv2d(feature_dim, attn_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(attn_dim, 1, kernel_size=1),
            )
            self.type_embed = nn.Embedding(4, self.TYPE_DIM)
            self.sextant_trunk = nn.Sequential(
                nn.Linear(feature_dim + self.TYPE_DIM, amb.hidden),
                nn.LayerNorm(amb.hidden),
                nn.GELU(),
                nn.Dropout(amb.dropout),
                nn.Linear(amb.hidden, amb.hidden),
                nn.LayerNorm(amb.hidden),
                nn.GELU(),
                nn.Dropout(amb.dropout),
            )
            self.sextant_dist = nn.Linear(amb.hidden, self.num_bins)
            self.sextant_rel = nn.Linear(amb.hidden, 1)
            nn.init.xavier_uniform_(self.sextant_rel.weight, gain=0.01)
            nn.init.zeros_(self.sextant_rel.bias)

            # Flip-invariant gate blending holistic and sextant mixture distributions.
            # Reads [pooled, mean_sextant_feat, s_hol, s_intra, s_inter, jsd].
            self.gate_net = nn.Sequential(
                nn.Linear(2 * feature_dim + 4, amb.hidden // 2),
                nn.LayerNorm(amb.hidden // 2),
                nn.GELU(),
                nn.Dropout(amb.dropout),
                nn.Linear(amb.hidden // 2, 1),
            )
            nn.init.xavier_uniform_(self.gate_net[-1].weight, gain=0.01)
            nn.init.zeros_(self.gate_net[-1].bias)

    def _pool_sextants(self, features: Tensor) -> Tensor:
        """Attention-pooled feature vector per sextant, shape ``(B, 6, C)``."""
        bsz, channels, height, width = features.shape
        feat_f = features.float()
        score_map = self.attn_scorer(feat_f)  # (B, 1, H, W)
        pooled_zones = []
        for ys, xs in sextant_slices(height, width, self.overlap):
            patch = feat_f[:, :, ys, xs].reshape(bsz, channels, -1)
            logits = score_map[:, 0, ys, xs].reshape(bsz, -1)
            weights = torch.softmax(logits, dim=-1).unsqueeze(1)
            pooled_zones.append((patch * weights).sum(dim=-1))
        return torch.stack(pooled_zones, dim=1)  # (B, 6, C)

    def _sample_keep_mask(self, bsz: int, device: torch.device) -> Tensor:
        """Boolean keep mask ``(B, 6)`` dropping random sextants while keeping >= 2."""
        keep = torch.rand((bsz, 6), device=device) >= self.sextant_dropout_p
        too_few = keep.sum(dim=1) < 2
        if bool(too_few.any()):
            rows = torch.nonzero(too_few, as_tuple=False).squeeze(-1)
            for r in rows.tolist():
                perm = torch.randperm(6, device=device)[:2]
                keep[r, perm] = True
        return keep

    def forward(
        self,
        features: Tensor,
        pooled: Tensor,
        hol_probs: Tensor,
        hol_spread: Tensor,
    ) -> dict[str, Tensor]:
        with torch.autocast(device_type=features.device.type, enabled=False):
            bsz = features.shape[0]
            c = self.centers.to(device=features.device, dtype=torch.float32)

            zone_feats = self._pool_sextants(features)  # (B, 6, C)
            type_emb = self.type_embed(self.type_ids).unsqueeze(0).expand(bsz, -1, -1)
            zone_in = torch.cat([zone_feats, type_emb], dim=-1)  # (B, 6, C + 32)
            zone_h = self.sextant_trunk(zone_in)  # (B, 6, hidden)

            zone_logits = self.sextant_dist(zone_h)  # (B, 6, K)
            zone_probs = torch.softmax(zone_logits.float(), dim=-1)  # (B, 6, K)
            rel_logits = self.sextant_rel(zone_h).squeeze(-1).float()  # (B, 6)
            weights = torch.softmax(rel_logits, dim=-1)  # (B, 6)

            sex_probs = (weights.unsqueeze(-1) * zone_probs).sum(dim=1)  # (B, K)
            sex_probs = sex_probs / sex_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            if self.training and self.sextant_dropout_p > 0.0:
                keep = self._sample_keep_mask(bsz, features.device)
                masked_logits = rel_logits.masked_fill(~keep, -1e9)
                drop_weights = torch.softmax(masked_logits, dim=-1)
                drop_probs = (drop_weights.unsqueeze(-1) * zone_probs).sum(dim=1)
                drop_probs = drop_probs / drop_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            else:
                drop_probs = sex_probs

            # Analytical ambiguity decomposition (exact Law of Total Variance + JSD).
            zone_means = (zone_probs * c).sum(dim=-1)  # (B, 6)
            zone_vars = (zone_probs * (c - zone_means.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(0.0)
            sex_mean = (weights * zone_means).sum(dim=-1)  # (B,)
            v_intra = (weights * zone_vars).sum(dim=-1).clamp_min(0.0)
            v_inter = (weights * (zone_means - sex_mean.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(0.0)
            s_intra = torch.sqrt(v_intra + 1e-12)
            s_inter = torch.sqrt(v_inter + 1e-12)
            s_sex = torch.sqrt(v_intra + v_inter + 1e-12)

            zone_ent = -(zone_probs * zone_probs.clamp_min(1e-12).log()).sum(dim=-1)  # (B, 6)
            sex_ent = -(sex_probs * sex_probs.clamp_min(1e-12).log()).sum(dim=-1)
            jsd = (sex_ent - (weights * zone_ent).sum(dim=-1)).clamp_min(0.0)

            # Single-pass Leave-One-Sextant-Out (LOSO) occlusion sensitivity.
            # Exact leave-one-out mean when each sextant j is masked out.
            eye = torch.eye(6, device=features.device, dtype=torch.bool).unsqueeze(0)
            w_expand = weights.unsqueeze(1).expand(bsz, 6, 6).masked_fill(eye, 0.0)
            w_rem = w_expand.sum(dim=-1, keepdim=True)
            uniform_loo = (~eye).float() / 5.0
            w_loo = torch.where(w_rem > 1e-6, w_expand / w_rem.clamp_min(1e-6), uniform_loo)
            loo_means = (w_loo * zone_means.unsqueeze(1)).sum(dim=-1)  # (B, 6)
            loso_sd = loo_means.std(dim=-1, unbiased=False)

            # Bilateral (left-right posterior) and inter-arch (upper-lower) asymmetries.
            lr_asym = 0.5 * (
                (zone_means[:, 0] - zone_means[:, 2]).abs()
                + (zone_means[:, 3] - zone_means[:, 5]).abs()
            )
            w_up = weights[:, :3].sum(dim=-1)
            w_lo = weights[:, 3:].sum(dim=-1)
            mu_up = torch.where(
                w_up > 1e-6,
                (weights[:, :3] * zone_means[:, :3]).sum(dim=-1) / w_up.clamp_min(1e-6),
                zone_means[:, :3].mean(dim=-1),
            )
            mu_lo = torch.where(
                w_lo > 1e-6,
                (weights[:, 3:] * zone_means[:, 3:]).sum(dim=-1) / w_lo.clamp_min(1e-6),
                zone_means[:, 3:].mean(dim=-1),
            )
            ul_asym = (mu_up - mu_lo).abs()

            # Effective number of contributing sextants in [1, 6].
            w_ent = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
            n_eff = torch.exp(w_ent).clamp(1.0, 6.0)

            # Flip-invariant fusion gate blending holistic and sextant mixture distributions.
            hol_p = hol_probs.float()
            hol_s = hol_spread.float()
            gate_in = torch.cat(
                [
                    pooled.float(),
                    zone_feats.mean(dim=1),
                    hol_s.unsqueeze(-1),
                    s_intra.unsqueeze(-1),
                    s_inter.unsqueeze(-1),
                    jsd.unsqueeze(-1),
                ],
                dim=-1,
            )
            gate = torch.sigmoid(self.gate_net(gate_in).squeeze(-1))  # (B,)
            g = gate.unsqueeze(-1)
            final_probs = (1.0 - g) * hol_p + g * sex_probs
            final_probs = final_probs / final_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            final_logits = torch.log(final_probs.clamp_min(1e-12))
            final_mean = expectation(final_probs, c)
            final_spread = spread(final_probs, c, final_mean)

            # Quantiles, skewness, and forensic age-18 probability (no grad needed for summaries).
            with torch.no_grad():
                qs = cdf_quantiles_torch(final_probs, c, (0.05, 0.50, 0.95))
                q05, a_med, q95 = qs[:, 0], qs[:, 1], qs[:, 2]
                width90 = (q95 - q05).clamp_min(1e-6)
                skew = (q95 + q05 - 2.0 * a_med) / width90
                p_under18 = cdf_at_threshold_torch(final_probs, c, 18.0)

            return {
                "logits": final_logits,
                "probs": final_probs,
                "age_pred": final_mean,
                "spread": final_spread,
                "seda_hol_probs": hol_p,
                "seda_sex_probs": sex_probs,
                "seda_drop_probs": drop_probs,
                "seda_zone_probs": zone_probs,
                "seda_zone_means": zone_means,
                "seda_weights": weights,
                "seda_gate": gate,
                "seda_hol_s": hol_s,
                "seda_sex_s": s_sex,
                "seda_s_total": final_spread,
                "seda_s_intra": s_intra,
                "seda_s_inter": s_inter,
                "seda_jsd": jsd,
                "seda_loso_sd": loso_sd,
                "seda_lr_asym": lr_asym,
                "seda_ul_asym": ul_asym,
                "seda_n_eff": n_eff,
                "seda_a_med": a_med,
                "seda_q05": q05,
                "seda_q95": q95,
                "seda_skew": skew,
                "seda_p_under18": p_under18,
            }
