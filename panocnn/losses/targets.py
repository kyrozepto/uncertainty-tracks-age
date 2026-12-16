"""Label distribution construction and the two quantities derived from it.

The target is built directly from the chronological age and a width, in three
explicit steps (ch03:526-590):

1. evaluate the unnormalised Gaussian on every bin centre,
2. sum them into a normalisation factor Z,
3. divide.

The division is written out rather than expressed as a softmax. Algebraically
``softmax(-(c-a)^2 / 2s^2)`` gives the same numbers, but softmax belongs to the
*prediction* side -- it turns the head's K logits into p -- and the whole point
of the divergence loss is that q and p come from different places. Keeping the
two constructions distinct also keeps the gradient story readable: sigma appears
only in q, so d(loss)/d(sigma) flows through the target shape and never through p.

Two different widths live in this module and must not be conflated:

* ``sigma`` -- the width of the *target*. Needs a label, so it exists only in
  training. Under the adaptive variant it is predicted per image.
* ``spread`` -- the standard deviation of the *predicted* distribution,
  sqrt(sum_k p_k (c_k - a_hat)^2). Needs no label, so it exists at inference too,
  and it is the quantity the uncertainty claim is actually about.

A warped bin grid changes which coordinate step 1 measures distance in, and
nothing else. ``centers_for`` returns the grid in years -- unevenly spaced once a
warp is active -- so ``expectation`` and ``spread`` keep producing years without
knowing a warp exists. ``target_grid_for`` returns the grid the target is built
on, which is uniform by construction, and ``warp_ages`` moves the label onto it.
When no warp is active the two grids are the same tensor, built by the same
``torch.linspace`` call as before, so the numbers are unchanged bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from torch import Tensor

__all__ = [
    "MIN_NORMALISER",
    "bin_centers",
    "centers_for",
    "expectation",
    "gaussian_target",
    "spread",
    "target_grid_for",
    "warp_ages",
    "warp_knots",
]

# Lower bound on Z (ch03:587). Guards the division when every exponential
# underflows -- an age far outside the bin range, which the config forbids but
# which a future extension might not.
MIN_NORMALISER = 1e-12


def bin_centers(num_bins: int, age_min: float, age_max: float, *, device=None, dtype=None):
    """The ordered grid of bin centres, inclusive of both endpoints."""
    import torch

    return torch.linspace(age_min, age_max, num_bins, device=device, dtype=dtype)


def centers_for(bins, *, device=None, dtype=None):
    """Bin centres in YEARS for ``bins``; unevenly spaced when a warp is active.

    The grid comes from :attr:`BinsConfig.centers`, which is the one definition of
    it. The unwarped branch still goes through ``torch.linspace`` so that a cell
    with no warp produces the identical tensor it produced before warps existed.
    """
    import torch

    if bins.warp.kind == "none":
        return bin_centers(bins.num_bins, bins.age_min, bins.age_max, device=device, dtype=dtype)
    return torch.tensor(bins.centers, device=device, dtype=dtype or torch.float32)


def target_grid_for(bins, *, device=None, dtype=None):
    """The grid the Gaussian target is built on -- uniform in the warped coordinate.

    Identical to :func:`centers_for` when no warp is active.
    """
    import torch

    if bins.warp.kind == "none":
        return bin_centers(bins.num_bins, bins.age_min, bins.age_max, device=device, dtype=dtype)
    return torch.tensor(bins.warped_grid, device=device, dtype=dtype or torch.float32)


def warp_knots(bins, *, device=None, dtype=None):
    """``phi`` sampled on a uniform age grid, or ``None`` when no warp is active."""
    import torch

    if bins.warp.kind == "none":
        return None
    return torch.tensor(bins.warp.knots, device=device, dtype=dtype or torch.float32)


def warp_ages(ages: Tensor, knots: Tensor, age_min: float, age_max: float) -> Tensor:
    """phi(ages) by linear interpolation between ``knots``, shape ``(B,)``.

    Vectorised counterpart of ``panocnn.config.schema.warp_forward``; the two are
    held to the same numbers by a test. Ages outside the domain clamp to its
    endpoints, which the config already forbids for real labels.
    """
    import torch

    knots = knots.to(torch.float32)
    ages = ages.to(torch.float32)

    segments = knots.numel() - 1
    step = (age_max - age_min) / segments
    position = ((ages - age_min) / step).clamp(0.0, float(segments))
    index = position.floor().long().clamp(0, segments - 1)
    fraction = position - index.to(position.dtype)

    low = knots[index]
    high = knots[index + 1]
    return low + fraction * (high - low)


def gaussian_target(ages: Tensor, centers: Tensor, sigma: Tensor | float) -> Tensor:
    """Normalised Gaussian label distribution q, shape ``(B, K)``.

    ``sigma`` may be a scalar (fixed width) or a per-image tensor of shape
    ``(B,)`` (adaptive width); the procedure is identical either way, which is
    why one function serves both variants.

    Computed in float32 regardless of the surrounding autocast: with K=401 and a
    narrow sigma the per-bin mass is small enough that fp16 loses the tail, and
    the tail is exactly what distinguishes a wide target from a narrow one.
    """
    import torch

    centers = centers.to(torch.float32)
    ages = ages.to(torch.float32).unsqueeze(-1)  # (B, 1)

    if not torch.is_tensor(sigma):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=ages.device)
    sigma = sigma.to(torch.float32)
    if sigma.ndim == 1:
        sigma = sigma.unsqueeze(-1)  # (B, 1)

    unnormalised = torch.exp(-((centers - ages) ** 2) / (2.0 * sigma**2))
    normaliser = unnormalised.sum(dim=-1, keepdim=True).clamp_min(MIN_NORMALISER)
    return unnormalised / normaliser


def expectation(probs: Tensor, centers: Tensor) -> Tensor:
    """Point estimate a_hat = sum_k c_k p_k, shape ``(B,)``, in years."""
    return (probs.to(centers.dtype) * centers).sum(dim=-1)


def spread(probs: Tensor, centers: Tensor, mean: Tensor | None = None) -> Tensor:
    """Predicted spread s = sqrt(sum_k p_k (c_k - a_hat)^2), shape ``(B,)``.

    ch03:1509 makes this mandatory at evaluation, so it is computed inside the
    head rather than left to the caller -- a model that produces a distribution
    always produces its spread.
    """
    import torch

    probs = probs.to(centers.dtype)
    if mean is None:
        mean = expectation(probs, centers)
    deviation = centers - mean.unsqueeze(-1)
    variance = (probs * deviation**2).sum(dim=-1)
    return torch.sqrt(variance.clamp_min(0.0))
