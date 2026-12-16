"""Typed configuration -- the single source of truth for every default.

Rules that the rest of the codebase depends on:

* Defaults live **here and nowhere else**. YAML files only override, and models
  and losses receive these objects directly rather than a hand-maintained
  ``cfg -> kwargs`` mapping.
* Every dataclass is frozen, so a resolved config cannot drift mid-run and the
  snapshot written to the run directory provably is what the model saw.
* Invariants from the methodology chapter are enforced in ``__post_init__``.
  A configuration that violates the protocol fails at load time, before a GPU
  hour is spent on it.

Numeric defaults trace to ``chapters/indonesian/proposal/ch03-methodology.tex``;
the chapter is authoritative wherever it disagrees with the old codebase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

__all__ = [
    "AmbiguityConfig",
    "AugmentConfig",
    "AuxiliaryConfig",
    "BackboneConfig",
    "BinsConfig",
    "DataConfig",
    "EvalConfig",
    "EvidenceConfig",
    "ExperimentConfig",
    "HeadConfig",
    "LiteratureConfig",
    "LoggingConfig",
    "LossConfig",
    "ModelConfig",
    "OptimConfig",
    "PairwiseConfig",
    "PatchConfig",
    "PathsConfig",
    "PoolingConfig",
    "SamplerConfig",
    "SigmaConfig",
    "SplitConfig",
    "TrainConfig",
    "UncertaintyConfig",
    "WarpConfig",
    "EFFECTIVE_BATCH_SIZE",
]

# ch03: effective batch is locked at 64 across every scenario and ablation cell,
# and is explicitly never ablated. Encoded as a constant so the check below reads
# as the protocol rule it is.
EFFECTIVE_BATCH_SIZE = 64

# Bucket edges for per-age-group MAE: decades, with open ends. The two oldest
# buckets -- (50, 60] and (60, inf) -- are the pre-registered secondary check
# location for the resolution ablation (A4).
DECADE_BUCKETS: tuple[tuple[float | None, float | None], ...] = (
    (None, 20.0),
    (20.0, 30.0),
    (30.0, 40.0),
    (40.0, 50.0),
    (50.0, 60.0),
    (60.0, None),
)


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Filesystem layout.

    The **defaults** are relative and platform-neutral, which is what keeps the
    package runnable on a laptop; ``test_config.py`` pins that property. Absolute
    Kaggle paths are legitimate *values*, injected as overrides by
    ``panocnn.platform.kaggle_overrides`` at launch so that the run snapshot
    records exactly which directories were read.

    ``cache_dir`` is **derived** from ``cache_root`` and the input resolution
    unless it is set explicitly (see :class:`ExperimentConfig`), following the
    ``img_<height>x<width>`` naming the cache builder uses. That is what lets a
    resolution ablation arm state its resolution and nothing else: launch-time
    overrides are applied after a cell's own, so a cell that named its own
    ``cache_dir`` would have it replaced by the launcher's and would silently
    train on the reference images at the reference resolution.
    """

    cache_root: str = "data/cache"
    cache_dir: str = ""
    metadata_csv: str = "data/cache/metadata.csv"
    splits_dir: str = "data/splits"
    runs_dir: str = "runs"
    report_dir: str = "reports"
    # N1 (F0040). Holds native.npy, reduced.npy and index.csv from the patch bake.
    patch_root: str = "data/patches"


# --------------------------------------------------------------------------
# Data and augmentation
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Input geometry and loader behaviour. ch03: tensors are B x 3 x 384 x 768."""

    image_height: int = 384
    image_width: int = 768
    age_min: float = 0.0
    age_max: float = 100.0
    num_workers: int = 2
    pin_memory: bool = False

    def __post_init__(self) -> None:
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("data.image_height and data.image_width must be positive")
        if self.age_max <= self.age_min:
            raise ValueError("data.age_max must exceed data.age_min")


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    """Online augmentation, train split only (ch03:483-514).

    Brightness and contrast jitter are pinned at zero deliberately: CLAHE has
    already normalised contrast in the offline stage, so photometric jitter
    would undo the preprocessing rather than add variety. Turning it on is a
    protocol change, not a tuning knob, so the check lives here.
    """

    enabled: bool = True
    hflip_p: float = 0.5
    coarse_dropout_p: float = 0.5
    min_holes: int = 1
    max_holes: int = 3
    hole_height_frac: float = 0.12
    hole_width_frac: float = 0.12
    fill_value: int = 0
    brightness_limit: float = 0.0
    contrast_limit: float = 0.0

    def __post_init__(self) -> None:
        for name in ("hflip_p", "coarse_dropout_p"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"augment.{name} must lie in [0, 1], got {value}")
        if self.min_holes < 1 or self.max_holes < self.min_holes:
            raise ValueError("augment requires 1 <= min_holes <= max_holes")
        if self.brightness_limit != 0.0 or self.contrast_limit != 0.0:
            raise ValueError(
                "augment.brightness_limit and augment.contrast_limit are pinned at 0.0 "
                "(ch03:486 -- CLAHE already normalised contrast offline). Changing them "
                "alters the preprocessing protocol and must be a deliberate edit here."
            )


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Data protocol.

    Protocol A (ch03:213-277): stratified 80/10/10 holdout on sex x age-quintile.
    Protocol B (ch03:279-301): 5-fold out-of-fold over the full population.
    """

    protocol: Literal["A", "B"] = "A"
    seed: int = 42
    val_frac: float = 0.10
    test_frac: float = 0.10
    age_buckets: int = 5
    n_folds: int = 5
    fold: int | None = None
    train_fraction: float = 1.0
    """Share of the training subset actually trained on (A8, deviations.md).

    Applied after the protocol has carved its subsets, so it shrinks ``train``
    and leaves ``val`` and ``test`` at full size. Under Protocol B that means the
    held-out fold is untouched and the out-of-fold set is still n = 5202, which
    is what keeps a reduced-data arm paired against the full-data one on the same
    samples. ``1.0`` is the whole training subset and every run before A8.
    """
    train_complement: bool = False
    """Train on the rows ``train_fraction`` leaves out instead of those it keeps (U1).

    At ``train_fraction = 0.5`` the nested prefix ``subsample_train`` draws is one
    half of the training subset; this is the other half. Two teachers, one per
    half, each predict the half they never saw, so every training image gets an
    out-of-sample error without the held-out fold being touched. ``False`` is
    every run before U1 and is left out of the config hash.
    """
    group_file: str | None = None
    """``id,group`` table of images that show one person (N1, F0040).

    Relative paths are read from the repository root. Inside one run a person's
    images may sit in one subset only, and the most held-out subset keeps them:
    test before validation before training. Training and validation copies are
    marked ``excluded`` while the held-out fold stays whole, so the out-of-fold
    pool is still n = 5202. ``None`` is every run before N1 and is left out of the
    config hash.
    """

    calib_seed: int | None = None
    """Hold half of validation out as a calibration subset (F0091).

    When set, the half ranked last by SHA-256 of ``"{calib_seed}:{id}"`` is labelled
    ``calib``. Training and checkpoint selection read ``val`` only, so calibration images
    never influence the model. ``None`` is every run before F0091 and is left out of the
    config hash.
    """

    def __post_init__(self) -> None:
        if self.train_complement and self.train_fraction >= 1.0:
            raise ValueError("split.train_complement requires split.train_fraction < 1")
        if not 0.0 < self.val_frac < 1.0 or not 0.0 < self.test_frac < 1.0:
            raise ValueError("split.val_frac and split.test_frac must lie in (0, 1)")
        if not 0.0 < self.train_fraction <= 1.0:
            raise ValueError("split.train_fraction must lie in (0, 1]")
        if self.val_frac + self.test_frac >= 1.0:
            raise ValueError("split.val_frac + split.test_frac must leave a training remainder")
        if self.age_buckets < 2:
            raise ValueError("split.age_buckets must be at least 2")
        if self.protocol == "B":
            if self.n_folds < 2:
                raise ValueError("split.n_folds must be at least 2 under protocol B")
            if self.fold is None:
                raise ValueError("split.fold must be set under protocol B (one run trains one fold)")
            if not 0 <= self.fold < self.n_folds:
                raise ValueError(f"split.fold must lie in [0, {self.n_folds}), got {self.fold}")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BackboneConfig:
    """Any timm model is reachable by name; there are no per-backbone wrappers."""

    timm_name: str = "resnext50_32x4d.fb_swsl_ig1b_ft_in1k"
    pretrained: bool = True
    # R1 (foundation prior). A ViT pretrained at 224 or 256 px reads the 384x768
    # input only when told its patch grid may change; ``False`` is every CNN cell
    # before R1 and is left out of the config hash.
    dynamic_img_size: bool = False
    # Recompute activations in the backward pass. Changes memory, not the model,
    # so it never enters the config hash.
    grad_checkpointing: bool = False


@dataclass(frozen=True, slots=True)
class HeadConfig:
    """Prediction head (ch03:689).

    LayerNorm rather than BatchNorm because the per-process batch is 16.
    """

    kind: Literal["distribution", "scalar"] = "distribution"
    hidden: int = 512
    depth: int = 3
    dropout: float = 0.25
    norm: Literal["layernorm", "none"] = "layernorm"

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("model.head.depth must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.head.dropout must lie in [0, 1)")


# Endpoints are compared with this slack before a warp is rejected: the knots are
# read back from a YAML file that a fitting run wrote, so they arrive as decimal
# text rather than as the float that produced them.
WARP_ENDPOINT_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class WarpConfig:
    """A monotone reparametrisation of the age axis, phi(a).

    The bin grid is uniform in ``phi`` rather than in years, so the Gaussian
    target keeps a constant width in the warped coordinate while its width in
    years follows however fast ``phi`` moves there. ``phi`` preserves the
    endpoints of the age domain, which is what keeps every sigma value, every
    metric and every downstream artifact in years: ``kind='none'`` is the
    identity and reproduces the unwarped grid exactly.

    ``knots`` are phi evaluated on ``len(knots)`` uniformly spaced ages spanning
    ``[age_min, age_max]``. They live in the config rather than in a file the run
    loads, so they enter ``config_hash`` and a warp cannot shift underneath a
    cell that has already reported a number.
    """

    kind: Literal["none", "piecewise_linear"] = "none"
    knots: tuple[float, ...] = ()
    # Largest tolerable gap in years between adjacent bin centres. A warp that
    # stretches the grid where the evidence is thin can push the spacing there to
    # the order of the error being measured, which would report quantisation as a
    # finding. Checked against the resolved grid at load time.
    quantization_max: float = 1.0

    def __post_init__(self) -> None:
        if self.quantization_max <= 0.0:
            raise ValueError("model.bins.warp.quantization_max must be positive")
        if self.kind == "none":
            if self.knots:
                raise ValueError(
                    "model.bins.warp.knots must be empty under kind='none'; "
                    "set kind='piecewise_linear' to use them"
                )
            return
        if len(self.knots) < 3:
            raise ValueError(
                "model.bins.warp.knots needs at least 3 values under "
                f"kind='piecewise_linear', got {len(self.knots)}"
            )
        for previous, current in zip(self.knots, self.knots[1:], strict=False):
            if current <= previous:
                raise ValueError(
                    "model.bins.warp.knots must increase strictly; "
                    f"{current} follows {previous}"
                )


def warp_forward(age: float, knots: tuple[float, ...], age_min: float, age_max: float) -> float:
    """phi(age), by linear interpolation between knots. Clamped to the domain."""
    if not knots:
        return age
    step = (age_max - age_min) / (len(knots) - 1)
    if age <= age_min:
        return knots[0]
    if age >= age_max:
        return knots[-1]
    position = (age - age_min) / step
    index = min(int(position), len(knots) - 2)
    fraction = position - index
    return knots[index] + fraction * (knots[index + 1] - knots[index])


def warp_inverse(value: float, knots: tuple[float, ...], age_min: float, age_max: float) -> float:
    """phi^-1(value). Single valued because the knots increase strictly."""
    if not knots:
        return value
    step = (age_max - age_min) / (len(knots) - 1)
    if value <= knots[0]:
        return age_min
    if value >= knots[-1]:
        return age_max
    index = len(knots) - 2
    for candidate in range(len(knots) - 1):
        if knots[candidate] <= value <= knots[candidate + 1]:
            index = candidate
            break
    span = knots[index + 1] - knots[index]
    fraction = (value - knots[index]) / span
    return age_min + step * (index + fraction)


@dataclass(frozen=True, slots=True)
class BinsConfig:
    """Ordered age bins for the label distribution (ch03:522-526).

    Reference is K=201 over [0, 100], i.e. a 0.5-year grid. Under a warp the grid
    is uniform in phi instead, so ``centers`` is still expressed in years but is
    no longer evenly spaced.
    """

    num_bins: int = 201
    age_min: float = 0.0
    age_max: float = 100.0
    warp: WarpConfig = field(default_factory=WarpConfig)

    def __post_init__(self) -> None:
        if self.num_bins < 2:
            raise ValueError("model.bins.num_bins must be at least 2")
        if self.age_max <= self.age_min:
            raise ValueError("model.bins.age_max must exceed model.bins.age_min")
        if self.warp.kind == "none":
            return

        knots = self.warp.knots
        moved_low = abs(knots[0] - self.age_min) > WARP_ENDPOINT_TOLERANCE
        moved_high = abs(knots[-1] - self.age_max) > WARP_ENDPOINT_TOLERANCE
        if moved_low or moved_high:
            raise ValueError(
                "model.bins.warp.knots must span the age domain exactly "
                f"({self.age_min}, {self.age_max}), got ({knots[0]}, {knots[-1]}); "
                "a warp that moves the endpoints changes the units of every sigma"
            )

        gap = self.max_gap
        if gap > self.warp.quantization_max:
            raise ValueError(
                f"the warped grid leaves a {gap:.4f}-year gap between adjacent bin "
                f"centres, above model.bins.warp.quantization_max="
                f"{self.warp.quantization_max}; raise model.bins.num_bins to at least "
                f"{self.min_bins_for_quantization()} or relax the bound deliberately"
            )

    @property
    def delta(self) -> float:
        """Spacing between adjacent bin centres, in the coordinate they are uniform in.

        Years when no warp is active; warped units otherwise, where the spacing in
        years is what ``max_gap`` reports.
        """
        return (self.age_max - self.age_min) / (self.num_bins - 1)

    @property
    def warped_grid(self) -> tuple[float, ...]:
        """The uniform grid u_k that the target distribution is built on."""
        step = self.delta
        return tuple(self.age_min + step * k for k in range(self.num_bins))

    @property
    def centers(self) -> tuple[float, ...]:
        """Bin centres c_k in YEARS, inclusive of both endpoints.

        The single source of the grid: the head, the objective and the persisted
        distribution file all read it from here rather than rebuilding it.
        """
        grid = self.warped_grid
        if self.warp.kind == "none":
            return grid
        knots, low, high = self.warp.knots, self.age_min, self.age_max
        return tuple(warp_inverse(u, knots, low, high) for u in grid)

    @property
    def max_gap(self) -> float:
        """Largest distance in years between adjacent bin centres."""
        centers = self.centers
        return max(b - a for a, b in zip(centers, centers[1:], strict=False))

    def min_bins_for_quantization(self, bound: float | None = None) -> int:
        """Smallest ``num_bins`` on the doubling ladder that meets the gap bound.

        ``bound`` defaults to this grid's own ``quantization_max``. It is an
        argument because the probe grids below have to disable the bound to be
        constructible at all, and would otherwise answer against infinity.
        """
        limit = self.warp.quantization_max if bound is None else bound
        candidate = self.num_bins
        relaxed = WarpConfig(
            kind=self.warp.kind, knots=self.warp.knots, quantization_max=float("inf")
        )
        for _ in range(12):
            candidate = candidate * 2 - 1
            probe = BinsConfig(
                num_bins=candidate,
                age_min=self.age_min,
                age_max=self.age_max,
                warp=relaxed,
            )
            if probe.max_gap <= limit:
                return candidate
        return candidate

    def warp_age(self, age: float) -> float:
        """phi(age); the identity when no warp is active."""
        if self.warp.kind == "none":
            return age
        return warp_forward(age, self.warp.knots, self.age_min, self.age_max)


@dataclass(frozen=True, slots=True)
class SigmaConfig:
    """Width of the Gaussian label distribution.

    ``none``     -- no distribution at all (the scalar regression anchor, M1).
    ``fixed``    -- every target uses ``value`` (M2, reference sigma = 2.0).
    ``adaptive`` -- a per-image sigma branch predicts the width (M3),
                    sigma_i = min + (max - min) * sigmoid(g(z)), ch03:594.
    """

    mode: Literal["none", "fixed", "adaptive"] = "fixed"
    value: float = 2.0
    min: float = 0.5
    max: float = 5.0
    init: float = 2.0
    hidden: int = 128
    depth: int = 2
    dropout: float = 0.25

    def __post_init__(self) -> None:
        if self.mode == "fixed" and self.value <= 0.0:
            raise ValueError("model.sigma.value must be positive under mode='fixed'")
        if self.mode != "adaptive":
            return

        if self.min <= 0.0:
            raise ValueError("model.sigma.min must be positive under mode='adaptive'")
        if not self.min < self.init < self.max:
            # ch03:596-601: the sigma branch bias is ln(v0 / (1 - v0)) with
            # v0 = (init - min) / (max - min). Non-strict bounds send v0 to 0 or
            # 1 and the bias to +-inf. This is exactly what pins the smallest
            # testable upper bound in ablation A3 at sigma_max = 3.
            raise ValueError(
                "model.sigma requires min < init < max strictly under mode='adaptive' "
                f"(got min={self.min}, init={self.init}, max={self.max}); otherwise the "
                "sigma-branch bias initialisation ln(v0/(1-v0)) is not finite"
            )
        if self.depth < 1:
            raise ValueError("model.sigma.depth must be at least 1")

    @property
    def v0(self) -> float:
        """Normalised initial width, ``(init - min) / (max - min)``."""
        return (self.init - self.min) / (self.max - self.min)

    @property
    def bias_init(self) -> float:
        """Sigma-branch output bias so that a fresh model predicts ``init``.

        ch03:596-601. With min=0.5, init=2.0, max=5.0 this is ln(0.4/0.6) =
        -0.4055; with max=3 it is ln(1.5) = +0.4055.
        """
        v0 = self.v0
        return math.log(v0 / (1.0 - v0))


@dataclass(frozen=True, slots=True)
class PoolingConfig:
    """Residual positional cross-attention; inactive under average pooling."""

    kind: Literal["avg", "spatial_attention"] = "avg"
    embed_dim: int = 256
    num_heads: int = 4
    position: Literal["sinusoidal_2d"] = "sinusoidal_2d"
    attention_dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("avg", "spatial_attention"):
            raise ValueError("unsupported model.pooling.kind")
        if self.embed_dim <= 0 or self.embed_dim % 4:
            raise ValueError("model.pooling.embed_dim must be positive and divisible by 4")
        if self.num_heads <= 0 or self.embed_dim % self.num_heads:
            raise ValueError("model.pooling.num_heads must divide embed_dim")
        if self.position != "sinusoidal_2d" or self.attention_dropout != 0.0:
            raise ValueError("pooling requires sinusoidal_2d positions and zero attention dropout")


@dataclass(frozen=True, slots=True)
class AuxiliaryConfig:
    """Training-only pixel-level auxiliary branch (G1, F0029).

    ``none``  -- no branch; the model is the one every earlier cell trained.
    ``pixel`` -- a 1x1 convolution over the backbone's last feature map predicts
                 an age distribution at every spatial position, on the same bin
                 grid as the head. This is the local branch of GLAE's
                 pixel-level auxiliary learning (Bao et al., 2023); their
                 feature rearrangement at its best setting, kernel = stride = r,
                 is algebraically this 1x1 convolution. Its loss is added to the
                 holistic objective and the branch is never read at inference,
                 so the deployed network is the reference architecture.

    The branch exists for its loss alone, so the objective lives here too:

    ``dldl_joint``            -- GLAE's own local loss: KL to the Gaussian target of
                                 width ``model.sigma.value`` plus |a - E[p]|, per position.
    ``unimodal_concentrated`` -- Li et al. (2022): Gaussian likelihood of the label
                                 under each position's own mean and variance, plus
                                 ``lambda_unimodal`` times the adjacent-bin hinge that
                                 keeps each local distribution unimodal about the label.

    ``weight`` scales the local term against the holistic one; GLAE sums the two.
    ``variance_floor`` (years squared) is added to every local variance, which
    bounds the concentrated loss away from a collapsed local distribution; UCL has
    no floor. It is added rather than clamped: a clamp zeroes the gradient that
    widens a spike, so a narrow, wrong position stays narrow (deviations.md, G1).
    ``warmup_epochs`` ramps the local term linearly from zero over that many
    epochs, so the backbone learns image features before the per-position
    pressure arrives at full strength; ``0`` applies it in full from the first step.
    """

    kind: Literal["none", "pixel"] = "none"
    objective: Literal["dldl_joint", "unimodal_concentrated"] = "dldl_joint"
    weight: float = 1.0
    lambda_unimodal: float = 1000.0
    variance_floor: float = 1.0
    warmup_epochs: int = 0

    def __post_init__(self) -> None:
        if (self.weight <= 0.0 or self.lambda_unimodal < 0.0 or self.variance_floor <= 0.0
                or self.warmup_epochs < 0):
            raise ValueError(
                "model.auxiliary requires weight > 0, lambda_unimodal >= 0, variance_floor > 0 "
                "and warmup_epochs >= 0"
            )
        settings = (self.objective, self.weight, self.lambda_unimodal, self.variance_floor,
                    self.warmup_epochs)
        if self.kind == "none" and settings != ("dldl_joint", 1.0, 1000.0, 1.0, 0):
            # Settings of an absent branch would be recorded in no hash and change
            # nothing, which is how a cell meant to carry the branch trains without it.
            raise ValueError(
                "model.auxiliary settings require kind='pixel'; under kind='none' leave them at "
                "their defaults"
            )


@dataclass(frozen=True, slots=True)
class UncertaintyConfig:
    """Error-coupled, age-factorised uncertainty heads (U1, F0030).

    Under the adaptive width (M3) sigma enters the loss only through the target
    ``q``. For Gaussians, ``KL(N(a, sigma^2) || N(a_hat, s^2))`` is
    ``ln(s / sigma) + (sigma^2 + (a - a_hat)^2) / 2s^2 - 1/2``; its derivative in
    sigma is ``sigma / s^2 - 1 / sigma``, zero at ``sigma = s`` whatever the error
    ``a - a_hat`` is. The width is pulled to the spread of the predicted
    distribution and to its prior, never to the case's error, and both follow age
    (F0009). This block adds a proper scoring rule on the error instead.

    ``none``          -- no heads; the model every earlier cell trained.
    ``error_coupled`` -- three read-out heads, each a Laplace scale ``b`` trained by
                         ``ln b + e / b``, whose minimiser is ``b = E[e | input]``:

      * ``xfit`` (the method): ``ln b = g(a_hat) + r(z)``. The curve ``g`` over
        predicted age is fit by its own Laplace term and absorbs what age
        explains; the residual ``r`` is trained with ``g`` held fixed, so its
        optimum is ``ln E[e / e^g | z]`` and it is centred within every age.
        ``e`` is the **cross-fitted** error: two half-data teachers inside the
        training subset each predict the half they did not see
        (``error_table``). A network's error on its own training images shrinks
        as it memorises them, so an in-sample target teaches the wrong ranking.
      * ``self`` (control): the same factorisation on the network's own detached
        in-sample error. Isolates the cross-fitting.
      * ``flat`` (ablation): one MLP for ``ln b``, cross-fitted target, no curve.
        Isolates the factorisation.

    The heads read ``a_hat`` detached, and the pooled feature detached unless
    ``detach = False``, which lets the ``xfit`` residual's gradient reach the
    backbone. Detached, no head sends gradient into the point path.

    ``knots`` evenly spaced knots of the piecewise-linear curve over the age
    domain; ``smooth`` weights its squared second differences. ``residual_l2``
    shrinks ``r`` toward zero, the prior that an image says nothing beyond age.
    ``warmup_epochs`` ramps the whole term in linearly. ``error_table`` is relative
    to ``paths.runs_dir``.
    """

    kind: Literal["none", "error_coupled"] = "none"
    error_table: str | None = None
    weight: float = 1.0
    knots: int = 21
    hidden: int = 128
    residual_l2: float = 0.01
    smooth: float = 1.0
    detach: bool = True
    warmup_epochs: int = 1

    def __post_init__(self) -> None:
        if (self.weight <= 0.0 or self.knots < 3 or self.hidden < 1 or self.residual_l2 < 0.0
                or self.smooth < 0.0 or self.warmup_epochs < 0):
            raise ValueError(
                "model.uncertainty requires weight > 0, knots >= 3, hidden >= 1, "
                "residual_l2 >= 0, smooth >= 0 and warmup_epochs >= 0"
            )
        if self.kind == "none":
            settings = (self.error_table, self.weight, self.knots, self.hidden,
                        self.residual_l2, self.smooth, self.detach, self.warmup_epochs)
            if settings != (None, 1.0, 21, 128, 0.01, 1.0, True, 1):
                # Settings of absent heads would enter no hash and change nothing.
                raise ValueError(
                    "model.uncertainty settings require kind='error_coupled'; under "
                    "kind='none' leave them at their defaults"
                )
        elif not self.error_table:
            raise ValueError(
                "model.uncertainty.kind='error_coupled' needs error_table, the "
                "cross-fitted errors of the training images"
            )


@dataclass(frozen=True, slots=True)
class PairwiseConfig:
    """Distributional comparator over the relative age of two images (O1, F0031).

    Order learning (Lim et al., ICLR 2020) supervises how two images are ordered
    rather than what each one is. Here the comparator predicts a distribution
    over ``Delta = phi(a_x) - phi(a_y)``, ``phi(a) = ln(a + 1)``, the geometric
    order Lim et al. use for age: a year is a large difference at eight and a
    small one at sixty, and the relative coordinate says so.

    ``none``         -- no comparator; the model every earlier cell trained.
    ``distribution`` -- each pooled feature is projected to ``embed_dim`` with
                        LayerNorm, a pair is read by one hidden layer over
                        ``[u_x, u_y, u_x - u_y]``, and the logits are symmetrised
                        to ``(s(x, y) + flip(s(y, x))) / 2`` so that
                        ``p(Delta | x, y) = p(-Delta | y, x)`` holds exactly.

    ``num_bins`` centres span ``[-delta_max, delta_max]``; the count is odd so that
    zero is a centre and the flip maps the grid onto itself. The target is a
    Gaussian of width ``sigma`` (in ``phi``) at the true difference, clipped onto
    the grid. ``weight`` scales the pair term against the absolute objective.
    Unlike U1's heads the comparator is not detached: its gradient reaches the
    backbone, which is the point of supervising relations.
    """

    kind: Literal["none", "distribution"] = "none"
    weight: float = 1.0
    num_bins: int = 151
    delta_max: float = 1.5
    sigma: float = 0.05
    embed_dim: int = 256
    hidden: int = 512
    dropout: float = 0.25

    def __post_init__(self) -> None:
        if self.kind not in ("none", "distribution"):
            raise ValueError("unsupported model.pairwise.kind")
        if (self.weight <= 0.0 or self.num_bins < 3 or self.num_bins % 2 == 0
                or self.delta_max <= 0.0 or self.sigma <= 0.0 or self.embed_dim < 1
                or self.hidden < 1 or not 0.0 <= self.dropout < 1.0):
            raise ValueError(
                "model.pairwise requires weight > 0, an odd num_bins >= 3, delta_max > 0, "
                "sigma > 0, embed_dim >= 1, hidden >= 1 and dropout in [0, 1)"
            )
        if self.kind == "none":
            settings = (self.weight, self.num_bins, self.delta_max, self.sigma,
                        self.embed_dim, self.hidden, self.dropout)
            if settings != (1.0, 151, 1.5, 0.05, 256, 512, 0.25):
                # Settings of an absent comparator would enter no hash and change nothing.
                raise ValueError(
                    "model.pairwise settings require kind='distribution'; under kind='none' "
                    "leave them at their defaults"
                )

    @property
    def step(self) -> float:
        return 2.0 * self.delta_max / (self.num_bins - 1)


@dataclass(frozen=True, slots=True)
class PatchConfig:
    """Anatomically located tooth tiles beside the whole radiograph (N1, F0040).

    ``none``  -- no branch; the model every earlier cell trained.
    ``tooth`` -- sixteen fixed tooth positions are read by one shared encoder and a
                 masked attention pool, and the result is added to the pooled whole
                 image feature through a zero-initialised linear map.

    ``detail`` selects the pixels and nothing else. ``native`` tiles are cut from the
    CLAHE source image. ``reduced`` tiles cover the same windows, cut from the cached
    384 x 768 image and enlarged to the same tile size, so they hold only the detail
    the whole-image input already has. Location, layout, masks and compute are equal.
    """

    kind: Literal["none", "tooth"] = "none"
    detail: Literal["native", "reduced"] = "native"
    encoder: str = "resnet18.a1_in1k"
    pretrained: bool = True
    tile: int = 256
    embed_dim: int = 256
    attention_hidden: int = 128
    dropout: float = 0.25

    def __post_init__(self) -> None:
        if self.kind not in ("none", "tooth") or self.detail not in ("native", "reduced"):
            raise ValueError("unsupported model.patches kind or detail")
        if (self.tile < 32 or self.embed_dim < 1 or self.attention_hidden < 1
                or not 0.0 <= self.dropout < 1.0):
            raise ValueError(
                "model.patches requires tile >= 32, embed_dim >= 1, attention_hidden >= 1 "
                "and dropout in [0, 1)"
            )
        if self.kind == "none":
            settings = (self.detail, self.encoder, self.pretrained, self.tile, self.embed_dim,
                        self.attention_hidden, self.dropout)
            if settings != ("native", "resnet18.a1_in1k", True, 256, 256, 128, 0.25):
                # Settings of an absent branch would enter no hash and change nothing.
                raise ValueError(
                    "model.patches settings require kind='tooth'; under kind='none' leave "
                    "them at their defaults"
                )


@dataclass(frozen=True, slots=True)
class EvidenceConfig:
    """Per-tooth age evidence, pooled in log space under an explicit age prior (N2).

    ``none``    -- no evidence block; the model every earlier cell trained.
    ``product`` -- every available tooth tile is an expert over the age bins, supervised
                   with the image's age on its own, and the experts are pooled as

                     log pi + g + beta / (1 + (T - 1) r) * sum_present l_t + sum_absent eta_t

                   ``pi`` is the training age distribution on the bin grid, ``g`` the
                   distribution head's logits, ``l_t`` a tile's evidence and ``eta_t`` what
                   the unavailability of a position says about age. ``r`` discounts teeth
                   that repeat one another: 0 adds them as independent given age, 1 averages
                   them. The tiles, their encoder and their detail are ``model.patches``.

    ``dependence='learned'`` trains ``r`` from ``dependence_init``; ``'fixed'`` holds it there,
    which gives the averaging control at 1.0 and the independence control at 0.0.
    ``missing_knots`` evenly spaced knots carry each position's piecewise-linear ``eta_t``;
    0 removes the term. ``weight_teeth`` and ``weight_global`` scale the experts' own terms
    against the pooled objective. The prior is the mean training target: a Gaussian-kernel
    histogram at ``prior_bandwidth`` mixed with a uniform ``prior_floor``.
    """

    kind: Literal["none", "product"] = "none"
    hidden: int = 256
    dropout: float = 0.25
    dependence: Literal["learned", "fixed"] = "learned"
    dependence_init: float = 0.5
    missing_knots: int = 11
    weight_teeth: float = 1.0
    weight_global: float = 1.0
    prior_bandwidth: float = 2.0
    prior_floor: float = 1.0e-3

    def __post_init__(self) -> None:
        if self.kind not in ("none", "product") or self.dependence not in ("learned", "fixed"):
            raise ValueError("unsupported model.evidence kind or dependence")
        if (self.hidden < 1 or not 0.0 <= self.dropout < 1.0 or self.missing_knots < 0
                or self.missing_knots == 1 or self.weight_teeth < 0.0 or self.weight_global < 0.0
                or self.prior_bandwidth <= 0.0 or not 0.0 < self.prior_floor < 1.0):
            raise ValueError(
                "model.evidence requires hidden >= 1, dropout in [0, 1), missing_knots 0 or >= 2, "
                "non-negative weights, prior_bandwidth > 0 and prior_floor in (0, 1)"
            )
        if self.dependence == "learned" and not 0.0 < self.dependence_init < 1.0:
            raise ValueError("model.evidence.dependence_init must lie in (0, 1) when learned")
        if self.dependence == "fixed" and not 0.0 <= self.dependence_init <= 1.0:
            raise ValueError("model.evidence.dependence_init must lie in [0, 1] when fixed")
        if self.kind == "none":
            settings = (self.hidden, self.dropout, self.dependence, self.dependence_init,
                        self.missing_knots, self.weight_teeth, self.weight_global,
                        self.prior_bandwidth, self.prior_floor)
            if settings != (256, 0.25, "learned", 0.5, 11, 1.0, 1.0, 2.0, 1.0e-3):
                # Settings of an absent block would enter no hash and change nothing.
                raise ValueError(
                    "model.evidence settings require kind='product'; under kind='none' leave "
                    "them at their defaults"
                )


@dataclass(frozen=True, slots=True)
class AmbiguityConfig:
    """Per-case forensic ambiguity heads and strictly proper objectives (U2, F0046).

    ``none``          -- no ambiguity block; every earlier model and objective is unchanged.
    ``crps_holistic`` -- exact differentiable discrete CRPS on the distribution head (no
                         Gaussian target and no KL), isolating strictly proper distributional
                         scoring from residual-blind target-width learning (F0042).
    ``faithful_asym`` -- faithful scalar head (L1 in years) plus an end-to-end two-piece
                         asymmetric Laplace scale head (beta-NLL) and non-crossing 7-quantile
                         pinball head reading gradient-scaled backbone features and detached
                         ``age_pred``.
    ``seda_crps``     -- Spatial Sextant Evidence-Decomposition CRPS: extracts 6 mirror-symmetric
                         anatomical dental sextant ROIs (2 arches x 3 columns) from the backbone
                         feature map via learned spatial attention, runs a shared flip-invariant
                         sextant distribution head with reliability weighting and stochastic
                         sextant dropout, fuses with the holistic CRPS distribution via a learned
                         gate, and supervises every level with exact discrete CRPS.
    """

    kind: Literal["none", "crps_holistic", "faithful_asym", "seda_crps"] = "none"
    hidden: int = 256
    dropout: float = 0.25
    sextant_dropout_p: float = 0.25
    sextant_overlap: float = 0.12
    weight_holistic: float = 0.30
    weight_mixture: float = 0.30
    weight_dropped: float = 0.30
    weight_sextants: float = 0.20
    beta_nll: float = 0.50
    backbone_grad_scale: float = 0.25
    weight_asym_nll: float = 0.50
    weight_pinball: float = 1.00
    min_scale: float = 0.25
    max_scale: float = 35.0

    def __post_init__(self) -> None:
        if self.kind not in ("none", "crps_holistic", "faithful_asym", "seda_crps"):
            raise ValueError("unsupported model.ambiguity.kind")
        if (
            self.hidden < 1
            or not 0.0 <= self.dropout < 1.0
            or not 0.0 <= self.sextant_dropout_p < 1.0
            or not 0.0 <= self.sextant_overlap < 0.4
            or self.weight_holistic < 0.0
            or self.weight_mixture < 0.0
            or self.weight_dropped < 0.0
            or self.weight_sextants < 0.0
            or not 0.0 <= self.beta_nll <= 1.0
            or not 0.0 <= self.backbone_grad_scale <= 1.0
            or self.weight_asym_nll < 0.0
            or self.weight_pinball < 0.0
            or self.min_scale <= 0.0
            or self.max_scale <= self.min_scale
        ):
            raise ValueError(
                "model.ambiguity requires hidden >= 1, dropout in [0, 1), sextant_dropout_p in "
                "[0, 1), sextant_overlap in [0, 0.4), non-negative loss weights, beta_nll and "
                "backbone_grad_scale in [0, 1], and 0 < min_scale < max_scale"
            )
        if self.kind == "none":
            settings = (
                self.hidden,
                self.dropout,
                self.sextant_dropout_p,
                self.sextant_overlap,
                self.weight_holistic,
                self.weight_mixture,
                self.weight_dropped,
                self.weight_sextants,
                self.beta_nll,
                self.backbone_grad_scale,
                self.weight_asym_nll,
                self.weight_pinball,
                self.min_scale,
                self.max_scale,
            )
            if settings != (256, 0.25, 0.25, 0.12, 0.30, 0.30, 0.30, 0.20, 0.50, 0.25, 0.50, 1.00, 0.25, 35.0):
                raise ValueError(
                    "model.ambiguity settings require kind != 'none'; under kind='none' leave "
                    "them at their defaults"
                )


@dataclass(frozen=True, slots=True)
class LiteratureConfig:
    """Published OPG forensic age estimation baselines and comparators (B1, F0047).

    ``none``       -- standard PanoCNN model; every earlier cell is unchanged.
    ``danet``      -- Vila-Blanco et al. (IEEE TMI, 2020): 5-block VGG-style CNN.
    ``dasnet``     -- Vila-Blanco et al. (IEEE TMI, 2020): dual-path Age + Sex CNN.
    ``densen``     -- Wang et al. (BMC Bioinformatics, 2022): SSR-Net 3-stage CNN.
    ``resnet_vit`` -- Yeom et al. (Scientific Reports, 2023): ResNet-50 + ViT hybrid.
    ``coral``      -- Cao et al. (PRL, 2020): rank-consistent ordinal regression on ResNeXt-50.
    ``dex``        -- Rothe et al. (IJCV, 2018): hard-CE 1-year bin classification + expectation.
    ``laplace_nll`` -- Kendall and Gal (NeurIPS, 2017): age + log Laplace scale on ResNeXt-50,
                      end-to-end heteroscedastic NLL, no stop-gradient (TMI F0090).
    """

    kind: Literal["none", "danet", "dasnet", "densen", "resnet_vit", "coral", "dex", "laplace_nll"] = "none"
    sex_weight: float = 1.0
    vit_dim: int = 384
    vit_depth: int = 4
    vit_heads: int = 6
    vit_dropout: float = 0.1
    coral_bins: int = 101
    dex_bins: int = 101

    def __post_init__(self) -> None:
        if self.kind not in ("none", "danet", "dasnet", "densen", "resnet_vit", "coral", "dex", "laplace_nll"):
            raise ValueError("unsupported model.literature.kind")
        if (
            self.sex_weight < 0.0
            or self.vit_dim < 16
            or self.vit_depth < 1
            or self.vit_heads < 1
            or self.vit_dim % self.vit_heads != 0
            or not 0.0 <= self.vit_dropout < 1.0
            or self.coral_bins < 3
            or self.dex_bins < 3
        ):
            raise ValueError(
                "model.literature requires non-negative sex_weight, valid vit_dim/depth/heads/"
                "dropout (vit_dim divisible by vit_heads), and coral_bins/dex_bins >= 3"
            )
        if self.kind == "none":
            settings = (
                self.sex_weight,
                self.vit_dim,
                self.vit_depth,
                self.vit_heads,
                self.vit_dropout,
                self.coral_bins,
                self.dex_bins,
            )
            if settings != (1.0, 384, 4, 6, 0.1, 101, 101):
                raise ValueError(
                    "model.literature settings require kind != 'none'; under kind='none' leave "
                    "them at their defaults"
                )


@dataclass(frozen=True, slots=True)
class ModelConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    bins: BinsConfig = field(default_factory=BinsConfig)
    sigma: SigmaConfig = field(default_factory=SigmaConfig)
    pooling: PoolingConfig = field(default_factory=PoolingConfig)
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    pairwise: PairwiseConfig = field(default_factory=PairwiseConfig)
    patches: PatchConfig = field(default_factory=PatchConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    ambiguity: AmbiguityConfig = field(default_factory=AmbiguityConfig)
    literature: LiteratureConfig = field(default_factory=LiteratureConfig)


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------

# Objectives that consume a predicted distribution, and are therefore coherent
# with a distribution head. Named as a set so that adding one is an edit here
# rather than a second inequality drifting out of step with the first.
_DISTRIBUTION_LOSSES = frozenset({"dldl_joint", "dldl_distill"})
_SCALAR_LOSSES = frozenset({"scalar_regression", "scalar_l1"})


@dataclass(frozen=True, slots=True)
class LossConfig:
    """Objective (ch03:1027-1090).

    ``dldl_joint``        -- lambda_KL * KL(q || p) + |a - a_hat|, the point term
                             in unnormalised years. Adaptive width adds
                             lambda_sigma * (ln sigma - ln sigma_prior)^2.
    ``scalar_regression`` -- Smooth-L1 (beta = 1) on the normalised residual.
    ``scalar_l1``         -- |a - a_hat| in years on the scalar head (Stage 0 control).
    ``dldl_distill``      -- ``dldl_joint`` plus a frozen teacher's tempered
                             cross-entropy. Post-registration only (Lampiran G).

    The three distillation fields live here rather than under ``paths`` because
    ``panocnn.eval.campaign`` strips ``paths.*`` from the config identity hash,
    and a run distilled from a different teacher is a different configuration,
    not the same one reading a different directory.

    ``teacher_checkpoint`` and ``train.init_from`` may contain ``{fold}``, which
    :func:`panocnn.train.run.resolve_run_path` fills from ``split.fold``. That is
    what keeps the teacher fold-local: fold k's student must be taught by the
    model that also held fold k out, or the out-of-fold set is contaminated.
    """

    name: str = "dldl_joint"
    lambda_kl: float = 1.0
    lambda_sigma: float = 0.05
    sigma_prior: float = 2.0
    smooth_l1_beta: float = 1.0
    kd_weight: float = 0.0
    kd_temperature: float = 2.0
    teacher_checkpoint: str | None = None

    def __post_init__(self) -> None:
        if self.lambda_kl < 0.0 or self.lambda_sigma < 0.0:
            raise ValueError("loss.lambda_kl and loss.lambda_sigma must be non-negative")
        if self.sigma_prior <= 0.0:
            raise ValueError("loss.sigma_prior must be positive")
        if self.smooth_l1_beta <= 0.0:
            raise ValueError("loss.smooth_l1_beta must be positive")
        if self.kd_weight < 0.0:
            raise ValueError("loss.kd_weight must be non-negative")
        if self.kd_temperature <= 0.0:
            raise ValueError("loss.kd_temperature must be positive")
        # Required even at kd_weight = 0: the control arm has to run the same
        # teacher forward pass as the distilled arm, otherwise the two differ in
        # compute as well as in the term under test and the comparison is not a
        # control any more.
        if self.name == "dldl_distill" and not self.teacher_checkpoint:
            raise ValueError(
                "loss.name='dldl_distill' requires loss.teacher_checkpoint; the control "
                "arm sets kd_weight=0.0 but still names its teacher, so that the two arms "
                "differ in exactly one scalar"
            )


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OptimConfig:
    """AdamW with separate backbone and head groups (ch03:1234-1289)."""

    lr_backbone: float = 7.5e-5
    lr_head: float = 1.0e-3
    weight_decay: float = 1.0e-4
    warmup_steps: int = 250
    scheduler: Literal["cosine", "constant"] = "cosine"
    grad_clip: float = 1.0
    # R1. Layer-wise learning-rate decay inside the backbone: the block at depth
    # ``i`` of ``L`` moves at ``lr_backbone * layer_decay ** (L - 1 - i)``, the
    # usual recipe for fine-tuning a ViT. ``1.0`` is off, every cell before R1,
    # and is left out of the config hash.
    layer_decay: float = 1.0

    def __post_init__(self) -> None:
        if self.lr_backbone <= 0.0 or self.lr_head <= 0.0:
            raise ValueError("train.optim learning rates must be positive")
        if not 0.0 < self.layer_decay <= 1.0:
            raise ValueError("train.optim.layer_decay must lie in (0, 1]")
        if self.warmup_steps < 0:
            raise ValueError("train.optim.warmup_steps must be non-negative")
        if self.grad_clip <= 0.0:
            raise ValueError("train.optim.grad_clip must be positive")


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    """How the training subset is cut into batches (O1, F0031).

    ``random``    -- a shuffled order, the loader every earlier cell used.
    ``neighbour`` -- each epoch the images are sorted by ``ln(a + 1)`` jittered by
                     ``U(-window, window)``, consecutive images are paired, the
                     pairs are shuffled and packed ``batch_size / 2`` per batch.
                     Random batches hold mostly far-apart ages, whose order is
                     easy; this puts close-age pairs in every batch. Each image is
                     still drawn once per epoch, so the step count and schedule
                     do not change. Seeded by the cell seed and the epoch.
    ``flat``      -- PS1 (F0043): an age-flattened draw with replacement, see below.
                     Seeded by the cell seed and the epoch.
    """

    kind: Literal["random", "neighbour", "flat"] = "random"
    window: float = 0.05
    # PS1 (F0043). ``flat`` draws each epoch's images with replacement, with
    # probability proportional to 1 / (images in the image's age bin), so the age
    # mix a batch sees is close to uniform over the training range. ``bin_width``
    # is the bin in years; ``max_ratio`` caps the largest draw probability at that
    # multiple of the smallest, so a handful of very old images is not repeated
    # dozens of times per epoch. The epoch keeps the training subset's length.
    bin_width: float = 5.0
    max_ratio: float = 10.0

    def __post_init__(self) -> None:
        if self.kind not in ("random", "neighbour", "flat"):
            raise ValueError("unsupported train.sampler.kind")
        if self.window < 0.0:
            raise ValueError("train.sampler.window must be non-negative")
        if self.kind != "neighbour" and self.window != 0.05:
            raise ValueError(
                "train.sampler.window requires kind='neighbour'; under other kinds leave "
                "it at its default"
            )
        if self.bin_width <= 0.0 or self.max_ratio < 1.0:
            raise ValueError("train.sampler.bin_width must be positive and max_ratio at least 1")
        if self.kind != "flat" and (self.bin_width != 5.0 or self.max_ratio != 10.0):
            raise ValueError(
                "train.sampler.bin_width and max_ratio require kind='flat'; under other kinds "
                "leave them at their defaults"
            )


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Training budget, uniform across every scenario and ablation cell."""

    epochs: int = 80
    batch_size: int = 16
    grad_accumulation: int = 2
    num_processes: int = 2
    precision: Literal["fp16", "bf16", "no"] = "fp16"
    early_stopping_patience: int = 20
    selection_metric: str = "val_mae"
    selection_mode: Literal["min", "max"] = "min"
    limit_batches: int | None = None
    # Warm start: weights only, no optimiser or scheduler state, so the run is a
    # fresh training schedule from a trained initialisation rather than a resume.
    # Accepts ``{fold}``, like ``loss.teacher_checkpoint``.
    init_from: str | None = None
    optim: OptimConfig = field(default_factory=OptimConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("train.epochs must be at least 1")
        for name in ("batch_size", "grad_accumulation", "num_processes"):
            if getattr(self, name) < 1:
                raise ValueError(f"train.{name} must be at least 1")
        if self.sampler.kind == "neighbour" and self.batch_size % 2:
            raise ValueError("train.sampler.kind='neighbour' packs pairs and needs an even batch_size")
        if self.early_stopping_patience < 1:
            raise ValueError("train.early_stopping_patience must be at least 1")
        if self.limit_batches is not None and self.limit_batches < 1:
            raise ValueError("train.limit_batches must be positive when set")

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accumulation * self.num_processes


# --------------------------------------------------------------------------
# Evaluation and logging
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Metric and inferential-statistics settings (ch03:1412-1578)."""

    buckets: tuple[tuple[float | None, float | None], ...] = DECADE_BUCKETS
    tolerance_years: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 10.0)
    bootstrap_n: int = 1000
    ci_level: float = 0.95
    bootstrap_seed: int = 20260808
    mde_years: float = 0.14
    saturation_tol: float = 0.1

    def __post_init__(self) -> None:
        if not self.buckets:
            raise ValueError("eval.buckets must not be empty")
        for lo, hi in self.buckets:
            if lo is not None and hi is not None and hi <= lo:
                raise ValueError(f"eval.buckets contains a non-increasing edge pair ({lo}, {hi})")
        if not self.tolerance_years:
            raise ValueError("eval.tolerance_years must not be empty")
        if self.bootstrap_n < 100:
            raise ValueError("eval.bootstrap_n must be at least 100 for a usable percentile CI")
        if not 0.5 < self.ci_level < 1.0:
            raise ValueError("eval.ci_level must lie in (0.5, 1)")
        if self.mde_years <= 0.0 or self.saturation_tol <= 0.0:
            raise ValueError("eval.mde_years and eval.saturation_tol must be positive")

    @property
    def oldest_buckets(self) -> tuple[tuple[float | None, float | None], ...]:
        """The two oldest buckets: A4's pre-registered secondary check (ch03:1404)."""
        return self.buckets[-2:]


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Where a run is watched from. Excluded from the config hash and from the
    isolation diff: two runs of the same experiment under different W&B names are
    the same experiment (see ``config.loader.HASH_EXCLUDED_PREFIXES``)."""

    wandb: bool = True
    project: str = "panocnn-thesis"
    entity: str | None = None
    group: str | None = None
    job_type: str = "train"
    run_name: str | None = None
    tags: tuple[str, ...] = ()
    mode: Literal["online", "offline", "disabled"] = "online"
    save_git_diff: bool = True
    # The manifest, the config snapshot, the isolation report and the epoch
    # history, uploaded with the metrics. Small, textual, and what makes a curve
    # on the dashboard traceable to the data and the code behind it.
    log_artifacts: bool = True
    # Weights. Off by default: 22 cells of checkpoints is a large upload for a
    # time-capped session, and the checkpoint the report reads is the local one.
    log_checkpoint: bool = False


# --------------------------------------------------------------------------
# Root
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """One fully resolved experiment cell.

    ``reference_config`` and ``declared_factor`` are what make factor isolation
    machine-checkable: a cell declares which single factor it is allowed to vary
    relative to its reference, and ``panocnn.exp.isolation`` verifies the claim
    by diffing the two resolved configs.
    """

    id: str = "unnamed"
    seed: int = 42
    reference_config: str | None = None
    declared_factor: str | None = None
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        train, model, loss = self.train, self.model, self.loss

        # The image cache directory follows the input resolution, because
        # reading a different resolution means reading different files. Deriving
        # it here rather than asking each cell to name it keeps the two from
        # disagreeing -- an ablation arm that requested 256x512 while reading
        # img_384x768 would downsample the reference images at load time and
        # report the result as a resolution effect.
        if not self.paths.cache_dir:
            derived = f"{self.paths.cache_root}/img_{self.data.image_height}x{self.data.image_width}"
            object.__setattr__(self, "paths", replace(self.paths, cache_dir=derived))

        # ch03:1270 -- effective batch is locked at 64 and never ablated.
        effective = train.effective_batch_size
        if effective != EFFECTIVE_BATCH_SIZE:
            raise ValueError(
                f"effective batch size is locked at {EFFECTIVE_BATCH_SIZE} "
                f"(batch_size x grad_accumulation x num_processes), got {effective} "
                f"= {train.batch_size} x {train.grad_accumulation} x {train.num_processes}"
            )

        # Head kind determines which objective and which width mode are coherent.
        if model.head.kind == "scalar":
            if model.sigma.mode != "none":
                raise ValueError("a scalar head has no distribution; set model.sigma.mode='none'")
            if loss.name not in _SCALAR_LOSSES:
                raise ValueError(
                    f"a scalar head requires loss.name in {sorted(_SCALAR_LOSSES)}, got {loss.name!r}"
                )
            # A scalar head never touches the bin grid: it normalises the age
            # against the domain and predicts one number. A warp declared here
            # would be recorded in the cell's identity and change nothing it does.
            if model.bins.warp.kind != "none":
                raise ValueError(
                    "a scalar head reads no bin grid; set model.bins.warp.kind='none'"
                )
        else:
            if model.sigma.mode == "none":
                raise ValueError("a distribution head requires model.sigma.mode of 'fixed' or 'adaptive'")
            # `dldl_distill` composes `dldl_joint` rather than replacing it, so it
            # is coherent with a distribution head for exactly the same reason.
            if loss.name not in _DISTRIBUTION_LOSSES:
                raise ValueError(
                    "a distribution head requires loss.name in "
                    f"{sorted(_DISTRIBUTION_LOSSES)}, got {loss.name!r}"
                )

        # The local branch predicts over the head's bin grid, and GLAE's local loss
        # needs one target width to build its Gaussian from.
        auxiliary = model.auxiliary
        if auxiliary.kind != "none":
            if model.head.kind != "distribution":
                raise ValueError(
                    "model.auxiliary.kind='pixel' predicts over the bin grid and requires "
                    "model.head.kind='distribution'"
                )
            if auxiliary.objective == "dldl_joint" and model.sigma.mode != "fixed":
                raise ValueError(
                    "model.auxiliary.objective='dldl_joint' builds its local target at "
                    "model.sigma.value and requires model.sigma.mode='fixed'"
                )

        # The references are read against the absolute head's distribution
        # (panocnn.eval.order), so the comparator needs one beside it.
        if model.pairwise.kind != "none" and model.head.kind != "distribution":
            raise ValueError(
                "model.pairwise.kind='distribution' is read against the absolute distribution "
                "and requires model.head.kind='distribution'"
            )

        # N1 is one change to the reference model. Its reading has no meaning
        # mixed with another branch or another pooling rule.
        if model.patches.kind != "none" and (
            model.pooling.kind != "avg" or auxiliary.kind != "none"
            or model.uncertainty.kind != "none" or model.pairwise.kind != "none"
        ):
            raise ValueError(
                "model.patches.kind='tooth' requires average pooling and no auxiliary, "
                "uncertainty or pairwise branch"
            )

        # N2 pools the tooth tiles with the distribution head's logits on one bin grid, and
        # the experts' targets are built at one width. Its pooled term is `dldl_joint`.
        evidence = model.evidence
        if evidence.kind != "none":
            if (model.patches.kind != "tooth" or model.head.kind != "distribution"
                    or model.sigma.mode != "fixed" or loss.name != "dldl_joint"
                    or model.bins.warp.kind != "none"):
                raise ValueError(
                    "model.evidence.kind='product' requires model.patches.kind='tooth', a "
                    "distribution head, model.sigma.mode='fixed', loss.name='dldl_joint' and "
                    "no age warp"
                )
            if evidence.prior_bandwidth != model.sigma.value:
                raise ValueError(
                    "model.evidence.prior_bandwidth must equal model.sigma.value, so that the "
                    "prior is the mean training target"
                )

        # U2. Per-case forensic ambiguity heads and proper objectives stand alone so that
        # every ambiguity reading is isolated from other experimental branches.
        ambiguity = model.ambiguity
        if ambiguity.kind != "none":
            if (
                model.pooling.kind != "avg"
                or auxiliary.kind != "none"
                or model.uncertainty.kind != "none"
                or model.pairwise.kind != "none"
                or model.patches.kind != "none"
                or evidence.kind != "none"
            ):
                raise ValueError(
                    "model.ambiguity requires average pooling and no auxiliary, uncertainty, "
                    "pairwise, patch or evidence branch"
                )
            if ambiguity.kind in ("crps_holistic", "seda_crps"):
                if (
                    model.head.kind != "distribution"
                    or model.sigma.mode != "fixed"
                    or loss.name != "dldl_joint"
                    or model.bins.warp.kind != "none"
                ):
                    raise ValueError(
                        f"model.ambiguity.kind={ambiguity.kind!r} requires a distribution head, "
                        "model.sigma.mode='fixed', loss.name='dldl_joint' and no age warp"
                    )
            elif ambiguity.kind == "faithful_asym":
                if (
                    model.head.kind != "scalar"
                    or model.sigma.mode != "none"
                    or loss.name != "scalar_l1"
                ):
                    raise ValueError(
                        "model.ambiguity.kind='faithful_asym' requires a scalar head, "
                        "model.sigma.mode='none' and loss.name='scalar_l1'"
                    )

        # B1. Published OPG forensic age estimation baselines stand alone so each
        # literature replication is cleanly isolated from experimental branches.
        literature = model.literature
        if literature.kind != "none":
            if (
                model.pooling.kind != "avg"
                or auxiliary.kind != "none"
                or model.uncertainty.kind != "none"
                or model.pairwise.kind != "none"
                or model.patches.kind != "none"
                or evidence.kind != "none"
                or ambiguity.kind != "none"
            ):
                raise ValueError(
                    "model.literature requires average pooling and no auxiliary, uncertainty, "
                    "pairwise, patch, evidence or ambiguity branch"
                )
            if literature.kind in ("danet", "dasnet", "densen", "resnet_vit"):
                if (
                    model.head.kind != "scalar"
                    or model.sigma.mode != "none"
                    or loss.name != "scalar_l1"
                ):
                    raise ValueError(
                        f"model.literature.kind={literature.kind!r} requires a scalar head, "
                        "model.sigma.mode='none' and loss.name='scalar_l1'"
                    )
            elif literature.kind in ("coral", "dex"):
                if (
                    model.head.kind != "distribution"
                    or model.sigma.mode != "fixed"
                    or loss.name != "dldl_joint"
                    or model.bins.warp.kind != "none"
                ):
                    raise ValueError(
                        f"model.literature.kind={literature.kind!r} requires a distribution head, "
                        "model.sigma.mode='fixed', loss.name='dldl_joint' and no age warp"
                    )

        # The bin grid and the dataset must agree on the age domain, otherwise
        # the expectation over bin centres is not comparable with the labels.
        if (model.bins.age_min, model.bins.age_max) != (self.data.age_min, self.data.age_max):
            raise ValueError(
                "model.bins age range must match data age range "
                f"({model.bins.age_min}, {model.bins.age_max}) != ({self.data.age_min}, {self.data.age_max})"
            )

        if self.declared_factor is not None and self.reference_config is None:
            raise ValueError("declared_factor requires reference_config to compare against")
