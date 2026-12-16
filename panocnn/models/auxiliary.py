"""The training-only pixel-level branch (G1, F0029).

GLAE (Bao et al., 2023) supervises every spatial position of the last feature
map with its own age distribution, then discards those local classifiers at
inference. Their feature rearrangement moves each group of r*r channels into an
r x r patch and convolves it with kernel r, stride r; at their best setting,
(16, 16), that is exactly a linear map from a position's channels to its logits,
so here it is written as the 1x1 convolution it is.

Zero-initialised and drawn from no random stream. A fresh branch predicts the
uniform distribution at every position and sends no gradient into the backbone
on the first step, so a paired seed starts from the reference model's exact
state -- the same backbone, head, data order, augmentation and dropout draws --
and the auxiliary pressure grows with the branch rather than arriving at full
strength from random logits.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["PixelClassifier"]


class PixelClassifier(nn.Module):
    """``(B, C, H, W)`` features -> ``(B, K, H, W)`` logits over the age bins."""

    def __init__(self, feature_dim: int, num_bins: int) -> None:
        super().__init__()
        # Parameters built from zeros rather than by nn.Conv2d, whose constructor
        # draws a Kaiming initialisation from the global generator even when it
        # is overwritten a line later.
        self.weight = nn.Parameter(torch.zeros(num_bins, feature_dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(num_bins))

    def forward(self, features: Tensor) -> Tensor:
        channels = self.weight.shape[1]
        if features.ndim != 4 or features.shape[1] != channels:
            raise ValueError(
                f"pixel branch expects (B, {channels}, H, W), got {tuple(features.shape)}"
            )
        return F.conv2d(features, self.weight, self.bias)
