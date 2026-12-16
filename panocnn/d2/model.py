"""SFCN (Peng et al., 2021) encoder with the D2 heads.

Heads (one encoder each; the encoder is never shared between runs):

* ``scalar``   -- linear age regression, L1 loss                      (dental M1)
* ``dldl``     -- K-bin softmax, KL(q_sigma || p) + L1, sigma = 2      (dental M2; SFCN's own loss family)
* ``adaptive`` -- as ``dldl`` with a per-scan sigma in [0.5, 5]        (dental M3)
* ``laplace``  -- scalar age + log-scale b, L1 + Laplace NLL of |e|    (likelihood head, dental U1/U2)
* ``laplace_e2e`` -- the ``laplace`` architecture trained by ln b + |e| / b alone, with no
                     stop-gradient and no L1 term: the end-to-end heteroscedastic baseline (TMI F0090)
* ``laplace_beta`` -- the ``laplace`` architecture trained end to end by the beta-NLL of Seitzer et al.
                     (2022) with beta = 0.5: each image's NLL is weighted by its stop-gradient variance
                     to the power beta, i.e. by b up to a constant, which removes the 1/b damping of the
                     location gradient that capped ``laplace_e2e`` brain predictions (TMI F0092)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from panocnn.losses.targets import bin_centers, expectation, gaussian_target, spread

HEADS = ("scalar", "dldl", "adaptive", "laplace", "laplace_e2e", "laplace_beta")
LAPLACE_HEADS = ("laplace", "laplace_e2e", "laplace_beta")


@dataclass
class D2Config:
    head: str = "dldl"
    channels: tuple[int, ...] = (32, 64, 128, 256, 256, 64)
    dropout: float = 0.5
    num_bins: int = 201
    age_min: float = 0.0
    age_max: float = 100.0
    sigma: float = 2.0
    sigma_min: float = 0.5
    sigma_max: float = 5.0
    sigma_init: float = 2.0
    lambda_kl: float = 1.0
    lambda_sigma: float = 0.05
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {self.head!r}")


def _block(cin: int, cout: int, pool: bool) -> nn.Sequential:
    if pool:
        return nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.MaxPool3d(2), nn.ReLU(inplace=True)
        )
    return nn.Sequential(nn.Conv3d(cin, cout, 1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class SFCN(nn.Module):
    def __init__(self, cfg: D2Config) -> None:
        super().__init__()
        self.cfg = cfg
        ch = (1, *cfg.channels)
        blocks = [_block(ch[i], ch[i + 1], pool=i < len(cfg.channels) - 1) for i in range(len(cfg.channels))]
        self.encoder = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(cfg.dropout)
        dim = cfg.channels[-1]
        self.register_buffer("centers", bin_centers(cfg.num_bins, cfg.age_min, cfg.age_max), persistent=False)
        if cfg.head in ("dldl", "adaptive"):
            self.out = nn.Linear(dim, cfg.num_bins)
        else:
            self.out = nn.Linear(dim, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.constant_(self.out.bias, 30.0)  # start near the cohort mean age
        if cfg.head == "adaptive":
            self.sigma_mlp = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))
            v0 = (cfg.sigma_init - cfg.sigma_min) / (cfg.sigma_max - cfg.sigma_min)
            nn.init.zeros_(self.sigma_mlp[-1].weight)
            nn.init.constant_(self.sigma_mlp[-1].bias, math.log(v0 / (1 - v0)))
        if cfg.head in LAPLACE_HEADS:
            self.scale = nn.Linear(dim, 1)
            nn.init.zeros_(self.scale.weight)
            nn.init.constant_(self.scale.bias, math.log(3.0))

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        z = self.drop(self.pool(self.encoder(x)).flatten(1))
        cfg = self.cfg
        out: dict[str, Tensor] = {}
        if cfg.head in ("dldl", "adaptive"):
            probs = torch.softmax(self.out(z).float(), dim=-1)
            age = expectation(probs, self.centers)
            out.update(probs=probs, age_pred=age, spread=spread(probs, self.centers, age))
            if cfg.head == "adaptive":
                v = torch.sigmoid(self.sigma_mlp(z).float().squeeze(-1))
                out["sigma"] = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * v
        else:
            out["age_pred"] = self.out(z).float().squeeze(-1)
            if cfg.head in LAPLACE_HEADS:
                out["log_scale"] = self.scale(z).float().squeeze(-1).clamp(-3.0, 4.0)
        return out


def d2_loss(cfg: D2Config, out: dict[str, Tensor], ages: Tensor) -> tuple[Tensor, dict[str, float]]:
    """Loss in float32. Mirrors ``DldlJointLoss`` for dldl/adaptive (KL + L1 + sigma anchor)."""
    ages = ages.float()
    err = ages - out["age_pred"]
    l1 = err.abs().mean()
    parts = {"l1": l1.item()}
    if cfg.head in ("dldl", "adaptive"):
        probs = out["probs"]
        sigma = out["sigma"] if cfg.head == "adaptive" else cfg.sigma
        centers = bin_centers(cfg.num_bins, cfg.age_min, cfg.age_max, device=probs.device, dtype=probs.dtype)
        q = gaussian_target(ages, centers, sigma)
        kl = (q * (torch.log(q.clamp_min(1e-12)) - torch.log(probs.clamp_min(1e-12)))).sum(-1).mean()
        total = cfg.lambda_kl * kl + l1
        parts["kl"] = kl.item()
        if cfg.head == "adaptive":
            pen = ((torch.log(out["sigma"]) - math.log(cfg.sigma_init)) ** 2).mean()
            total = total + cfg.lambda_sigma * pen
            parts.update(sigma_reg=pen.item(), sigma_mean=out["sigma"].mean().item())
        return total, parts
    if cfg.head == "laplace":
        ls = out["log_scale"]
        nll = (ls + err.detach().abs() * torch.exp(-ls)).mean()
        parts["nll"] = nll.item()
        return l1 + nll, parts
    if cfg.head == "laplace_e2e":
        ls = out["log_scale"]
        nll = (ls + err.abs() * torch.exp(-ls)).mean()
        parts["nll"] = nll.item()
        return nll, parts
    if cfg.head == "laplace_beta":
        # beta-NLL (Seitzer et al., 2022), beta = 0.5: weight = stop-gradient Var^0.5 = sqrt(2) b, and the
        # constant sqrt(2) is dropped. The location gradient is then -sign(e), as for L1, while b still
        # receives the NLL gradient 1 - |e| / b (times the weight), i.e. b is pulled towards |e|.
        ls = out["log_scale"]
        per = ls + err.abs() * torch.exp(-ls)
        nll = (torch.exp(ls).detach() * per).mean()
        parts["nll"] = per.mean().item()
        return nll, parts
    return l1, parts
