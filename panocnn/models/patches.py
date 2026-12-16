"""The tooth-tile branch of N1 (F0040).

One small encoder reads every available tooth tile. A learned embedding says which FDI
position a tile came from, and a masked attention pool reduces the set to one vector.
That vector is added to the pooled whole-image feature through a zero-initialised linear
map, so a fresh model predicts exactly what the whole-image model predicts.

A radiograph with no tile gets a zero vector and falls back on the whole image.
"""

from __future__ import annotations

import timm
import torch
from torch import Tensor, nn

from ..config import PatchConfig
from ..data.dataset import IMAGENET_MEAN, IMAGENET_STD
from ..data.patches import NUM_POSITIONS

__all__ = ["PatchBranch"]


class PatchBranch(nn.Module):
    def __init__(self, feature_dim: int, cfg: PatchConfig) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            cfg.encoder, pretrained=cfg.pretrained, num_classes=0, global_pool="avg"
        )
        # Forked, so that building this branch leaves the global generator where the
        # whole-image arm of the same seed has it.
        with torch.random.fork_rng(devices=[]):
            self.project = nn.Sequential(
                nn.Linear(self.encoder.num_features, cfg.embed_dim), nn.LayerNorm(cfg.embed_dim)
            )
            self.position = nn.Parameter(torch.zeros(NUM_POSITIONS, cfg.embed_dim))
            nn.init.trunc_normal_(self.position, std=0.02)
            self.score = nn.Sequential(
                nn.Linear(cfg.embed_dim, cfg.attention_hidden), nn.GELU(),
                nn.Linear(cfg.attention_hidden, 1),
            )
            self.fuse = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.embed_dim, feature_dim))
        nn.init.zeros_(self.fuse[1].weight)
        nn.init.zeros_(self.fuse[1].bias)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _encode(self, tiles: Tensor) -> Tensor:
        pixels = tiles.float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
        return self.project(self.encoder((pixels - self.mean) / self.std))

    def forward(self, tiles: Tensor, mask: Tensor) -> Tensor:
        """``tiles`` is ``(B, P, H, W)`` uint8, ``mask`` is ``(B, P)`` bool; returns ``(B, D)``."""
        batch, positions = mask.shape
        if not mask.any():
            # DDP needs every parameter in the graph, so one blank tile keeps it whole.
            token = self._encode(tiles[:1, 0]) + self.position[:1]
            touched = self.fuse(token).sum() + self.score(token).sum()
            return torch.zeros(batch, self.fuse[1].out_features, device=tiles.device,
                               dtype=touched.dtype) + 0.0 * touched

        tokens = self._encode(tiles[mask])
        tokens = tokens + self.position.expand(batch, -1, -1)[mask]
        logits = torch.full((batch, positions), -1e4, device=tiles.device, dtype=tokens.dtype)
        # Under autocast the score layers return half precision, while the float32 position
        # embedding has kept the tokens in single precision.
        logits = logits.masked_scatter(mask, self.score(tokens).squeeze(-1).to(logits.dtype))
        slots = torch.zeros(batch, positions, tokens.shape[-1], device=tiles.device, dtype=tokens.dtype)
        slots = slots.masked_scatter(mask.unsqueeze(-1).expand_as(slots), tokens)
        return self.fuse((logits.softmax(dim=1).unsqueeze(-1) * slots).sum(dim=1))
