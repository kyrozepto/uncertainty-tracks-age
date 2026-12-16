"""Residual attention over an NCHW spatial map, including rectangular maps."""

import torch
from torch import Tensor, nn

from ..config import PoolingConfig


def sinusoidal_2d(height: int, width: int, dim: int, *, device=None) -> Tensor:
    """Row-major [H*W,D] positions: sin/cos(y), sin/cos(x), computed in float32."""
    if height < 1 or width < 1 or dim < 4 or dim % 4:
        raise ValueError("positive spatial sizes and dimension divisible by four required")
    frequency = 10000.0 ** (-torch.arange(dim // 4, device=device).float() / (dim // 4))
    y, x = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    y = y.reshape(-1, 1).float() * frequency
    x = x.reshape(-1, 1).float() * frequency
    return torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1)


class SpatialAttentionPool(nn.Module):
    def __init__(self, feature_dim: int, cfg: PoolingConfig) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.project = nn.Linear(feature_dim, cfg.embed_dim)
        self.query = nn.Parameter(torch.empty(1, 1, cfg.embed_dim))
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.MultiheadAttention(
            cfg.embed_dim, cfg.num_heads, dropout=cfg.attention_dropout, batch_first=True
        )
        self.residual = nn.Linear(cfg.embed_dim, feature_dim)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, features: Tensor) -> Tensor:
        if not isinstance(features, Tensor) or features.ndim != 4:
            raise ValueError("spatial_attention requires a single NCHW feature map")
        batch, channels, height, width = features.shape
        if channels != self.feature_dim or height < 1 or width < 1:
            raise ValueError(f"unsupported NCHW feature-map shape: {tuple(features.shape)}")
        average = features.mean(dim=(2, 3))
        tokens = self.project(features.flatten(2).transpose(1, 2))
        tokens = tokens + sinusoidal_2d(
            height, width, tokens.shape[-1], device=tokens.device
        ).to(tokens.dtype)
        attended, _ = self.attention(
            self.query.expand(batch, -1, -1), tokens, tokens, need_weights=False
        )
        return average + self.residual(attended[:, 0])
