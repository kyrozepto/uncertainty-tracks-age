"""Batches of close-age pairs (O1, F0031), and age-flattened epochs (PS1, F0043).

A shuffled loader puts sixteen ages drawn from the whole population in a batch,
so nearly every pair the comparator sees is far apart and easy to order. The
neighbour sampler keeps the epoch a permutation of the training subset -- every
image once, the same number of batches -- and only changes which images share a
batch: half of each batch is close-age pairs.

Each epoch:

1. key every image by ``ln(a + 1) + U(-window, window)``,
2. sort by the key and pair consecutive images,
3. shuffle the pairs and pack ``batch_size / 2`` of them per batch; an odd image
   left over goes last.

The jitter is what makes the pairs change between epochs; ``window`` is in the
comparator's coordinate, so ``0.05`` is about a year at twenty and three at sixty.
The draw comes from a private generator seeded by the cell seed and the epoch,
never from the global one, so every process of a distributed run draws the same
batch list and accelerate can shard it, and a resumed run that is told its epoch
draws the batches the uninterrupted run would have.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np

__all__ = ["FlatAgeBatchSampler", "NeighbourBatchSampler", "flat_age_weights", "flat_batches", "neighbour_batches"]

# phi(a) = ln(a + 1), as in panocnn.models.pairwise; restated rather than imported
# so the data layer does not need torch to plan an epoch.
_OFFSET = 1.0


def neighbour_batches(
    ages: Sequence[float], batch_size: int, window: float, seed: int, epoch: int
) -> list[list[int]]:
    """One epoch of batches over ``range(len(ages))``; each index exactly once."""
    if batch_size < 2 or batch_size % 2:
        raise ValueError("the neighbour sampler packs pairs and needs an even batch_size >= 2")
    count = len(ages)
    if count == 0:
        return []
    rng = np.random.default_rng([int(seed), int(epoch), 0x4F31])
    key = np.log(np.asarray(ages, dtype=np.float64) + _OFFSET)
    key = key + rng.uniform(-window, window, size=count)
    # Stable sort with the index as a tie-break, so equal keys are deterministic.
    order = np.lexsort((np.arange(count), key))
    units = [order[i:i + 2].tolist() for i in range(0, count - 1, 2)]
    rng.shuffle(units)
    if count % 2:
        # The image left over by an odd count goes last, so only the final batch is short.
        units.append([int(order[-1])])
    per_batch = batch_size // 2
    return [
        [index for unit in units[start:start + per_batch] for index in unit]
        for start in range(0, len(units), per_batch)
    ]


class NeighbourBatchSampler:
    """A ``batch_sampler`` for :class:`torch.utils.data.DataLoader`.

    ``batch_size`` and ``drop_last`` are attributes because accelerate reads them
    when it shards a custom batch sampler across processes.
    """

    def __init__(self, ages: Sequence[float], batch_size: int, *, window: float, seed: int) -> None:
        self.ages = [float(a) for a in ages]
        self.batch_size = int(batch_size)
        self.drop_last = False
        self.window = float(window)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size < 2 or self.batch_size % 2:
            raise ValueError("the neighbour sampler packs pairs and needs an even batch_size >= 2")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        yield from neighbour_batches(self.ages, self.batch_size, self.window, self.seed, self.epoch)

    def __len__(self) -> int:
        return math.ceil(math.ceil(len(self.ages) / 2) / (self.batch_size // 2))


# --------------------------------------------------------------------------- PS1


def flat_age_weights(ages: Sequence[float], bin_width: float, max_ratio: float) -> np.ndarray:
    """Draw probabilities that flatten the age mix over ``bin_width``-year bins.

    Each image gets ``1 / (images in its bin)``, so every occupied bin is drawn
    equally often; the largest probability is then capped at ``max_ratio`` times the
    smallest, and the vector is normalised. Bins are anchored at age 0.
    """
    a = np.asarray(ages, dtype=np.float64)
    if a.size == 0:
        return a
    if bin_width <= 0.0 or max_ratio < 1.0:
        raise ValueError("bin_width must be positive and max_ratio at least 1")
    bins = np.floor(a / bin_width).astype(np.int64)
    _, inverse, counts = np.unique(bins, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse].astype(np.float64)
    w = np.minimum(w, w.min() * max_ratio)
    return w / w.sum()


def flat_batches(
    ages: Sequence[float], batch_size: int, bin_width: float, max_ratio: float, seed: int, epoch: int
) -> list[list[int]]:
    """One epoch of ``len(ages)`` draws with replacement under :func:`flat_age_weights`."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    count = len(ages)
    if count == 0:
        return []
    rng = np.random.default_rng([int(seed), int(epoch), 0x5051])
    draws = rng.choice(count, size=count, replace=True, p=flat_age_weights(ages, bin_width, max_ratio))
    return [draws[i:i + batch_size].tolist() for i in range(0, count, batch_size)]


class FlatAgeBatchSampler:
    """A ``batch_sampler`` drawing an age-flattened epoch; see :func:`flat_batches`.

    Same contract as :class:`NeighbourBatchSampler`: the draw comes from a private
    generator seeded by the cell seed and the epoch, so every process draws the same
    batch list and accelerate can shard it, and a resumed run draws the epoch it
    resumes at. The epoch length, and so the optimiser schedule, is that of the
    shuffled loader.
    """

    def __init__(self, ages: Sequence[float], batch_size: int, *, bin_width: float,
                 max_ratio: float, seed: int) -> None:
        self.ages = [float(a) for a in ages]
        self.batch_size = int(batch_size)
        self.drop_last = False
        self.bin_width = float(bin_width)
        self.max_ratio = float(max_ratio)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        yield from flat_batches(self.ages, self.batch_size, self.bin_width, self.max_ratio,
                                self.seed, self.epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.ages) / self.batch_size)
