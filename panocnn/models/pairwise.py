"""Distributional comparator over the relative age of two images (O1, F0031).

Order learning (Lim et al., ICLR 2020) trains a comparator on image pairs and
estimates an age by comparing a new image with references of known age. Lim et
al. classify a pair into three classes; here the comparator predicts a whole
distribution over ``Delta = phi(a_x) - phi(a_y)``, ``phi(a) = ln(a + 1)``, the
relative counterpart of the absolute head's ordered distribution. The reasons
for the coordinate and the settings are in :class:`panocnn.config.PairwiseConfig`.

Antisymmetry is built in rather than learned. The raw scores ``s(x, y)`` of an
MLP over ``[u_x, u_y, u_x - u_y]`` carry no constraint, so the logits are
``(s(x, y) + flip(s(y, x))) / 2``: swapping the images reverses the grid, and
``p(Delta | x, y) = p(-Delta | y, x)`` holds to the last bit. The grid is odd and
centred on zero, which is what makes the flip map it onto itself.

The module is built inside a forked random state seeded privately, so adding it
draws nothing from the global generator: the backbone, the head, the data order
and the augmentation of a paired seed are those of the model without it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import PairwiseConfig

__all__ = [
    "ORDER_OFFSET", "PairComparator", "phi", "delta_centers", "expected_delta", "parameter_count",
]

# phi(a) = ln(a + ORDER_OFFSET). One year keeps the youngest ages finite and
# still compresses the adult range, where a year changes the radiograph least.
ORDER_OFFSET = 1.0
# The comparator's private initialisation seed.
_INIT_SEED = 4


def phi(age: Tensor) -> Tensor:
    """The geometric order coordinate, ``ln(a + 1)``, in float32."""
    return torch.log(age.float() + ORDER_OFFSET)


def delta_centers(cfg: PairwiseConfig, *, device=None) -> Tensor:
    """The ``num_bins`` centres of the relative grid, symmetric about zero."""
    return torch.linspace(-cfg.delta_max, cfg.delta_max, cfg.num_bins, device=device)


class PairComparator(nn.Module):
    """``embed(pooled) -> u``; ``log_probs(u_x, u_y) -> log p(Delta | x, y)``."""

    def __init__(self, in_dim: int, cfg: PairwiseConfig) -> None:
        super().__init__()
        self.num_bins = cfg.num_bins
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_INIT_SEED)
            self.project = nn.Sequential(nn.Linear(in_dim, cfg.embed_dim), nn.LayerNorm(cfg.embed_dim))
            layers: list[nn.Module] = [nn.Linear(3 * cfg.embed_dim, cfg.hidden),
                                       nn.LayerNorm(cfg.hidden), nn.GELU()]
            if cfg.dropout > 0.0:
                layers.append(nn.Dropout(cfg.dropout))
            layers.append(nn.Linear(cfg.hidden, cfg.num_bins))
            self.score = nn.Sequential(*layers)
        self.register_buffer("centers", delta_centers(cfg), persistent=False)

    def embed(self, pooled: Tensor) -> Tensor:
        return self.project(pooled)

    def _scores(self, first: Tensor, second: Tensor) -> Tensor:
        first, second = torch.broadcast_tensors(first, second)
        return self.score(torch.cat([first, second, first - second], dim=-1))

    def log_probs(self, first: Tensor, second: Tensor) -> Tensor:
        """``log p(Delta | first, second)`` over the grid, broadcasting the leading dims.

        float32: the per-bin mass of 151 bins is small enough that fp16 loses the
        tails, and the tails are what a reference far from the image contributes.
        """
        forward = self._scores(first, second).float()
        backward = self._scores(second, first).float()
        logits = (forward + torch.flip(backward, dims=[-1])) / 2.0
        return torch.log_softmax(logits, dim=-1)

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        """Every ordered pair of the batch: ``pair_log_probs`` of shape ``(B, B, K)``.

        Entry ``[i, j]`` is ``log p(phi(a_i) - phi(a_j))``. The diagonal compares an
        image with itself and is masked by the loss.
        """
        embedded = self.embed(pooled)
        return {
            "pair_embed": embedded,
            "pair_log_probs": self.log_probs(embedded[:, None, :], embedded[None, :, :]),
        }


def expected_delta(log_probs: Tensor, centers: Tensor) -> Tensor:
    """``E[Delta]`` under each comparison, in the ``phi`` coordinate."""
    return (log_probs.exp() * centers).sum(dim=-1)


def parameter_count(in_dim: int, cfg: PairwiseConfig) -> int:
    """Closed form, so a test can check the module independently."""
    project = in_dim * cfg.embed_dim + cfg.embed_dim + 2 * cfg.embed_dim
    hidden = 3 * cfg.embed_dim * cfg.hidden + cfg.hidden + 2 * cfg.hidden
    return project + hidden + cfg.hidden * cfg.num_bins + cfg.num_bins

