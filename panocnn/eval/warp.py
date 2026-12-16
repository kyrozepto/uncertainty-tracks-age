"""Fitting the age warp phi from the geometry of the pooled feature space.

The claim this module exists to test is that the age axis is the wrong ruler.
Dental maturation leaves sharp evidence while the roots are still closing and
almost none afterwards, so a year near 15 and a year near 70 are not the same
distance apart in anything the images actually record. A bin grid that is uniform
in years therefore spends its resolution where the evidence is thin, and a target
width that is constant in years is a different amount of smoothing at each end of
the axis.

``phi`` is estimated as arc length along the age-ordered trajectory through the
pooled feature space, measured on a k-nearest-neighbour graph, then rescaled onto
the age domain so that it preserves both endpoints. Grid resolution and sigma
are then constant in ``phi`` and vary in years exactly as fast as the evidence
does.

Nothing here trains anything. It reads the features a previous ``panocnn
explain`` run persisted and writes a config fragment, so the fit is a value in
the experiment's identity rather than a file the run loads behind its own back.

Two methods:

``geodesic``
    The estimate itself.

``matched-power``
    The control. ``phi(a) = age_min + span * t**gamma``, with ``gamma`` chosen so
    the curve departs from the identity by the same L2 distance as the geodesic
    fit does. It uses no features at all. It exists so that a result cannot be
    explained by "any non-uniform grid would have done this": the two arms warp
    the axis by the same amount and differ only in shape.

**Under Protocol B the axis is fitted per fold, and it has to be.** Fold ``k`` is
evaluated on the images it held out; a warp fitted once over Protocol A's training
subset was shaped by roughly four fifths of every fold's held-out set, through
those images' ages. The quantity that leaks is small -- twenty-one numbers
describing a population-level curve -- but it is label-derived and systematic, and
the whole purpose of the out-of-fold protocol is an evaluation set nothing in the
model has seen. So fold ``k``'s warp is fitted from fold ``k``'s own model over
fold ``k``'s own training subset, which is the same rule the distillation campaign
applies to its teachers.

One bin count spans every cell of a sweep, folds included: the widest gap over all
the fitted axes decides it. Letting a fold pick its own would make the folds
different configurations and the out-of-fold concatenation a pool of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "WarpError",
    "WarpFit",
    "fit_geodesic_warp",
    "fit_matched_power_warp",
    "load_fits",
    "render_warp_config",
    "render_warp_oof_sweep",
    "render_warp_sweep",
    "run_emit_warp_sweep",
    "run_fit_warp",
]

# The graph must be connected before a shortest path between two slices means
# anything. k is doubled until it is, and this is where the doubling gives up.
MAX_NEIGHBOURS = 128

# Floor on the gap between adjacent knots, in years of the warped coordinate.
# `BinsConfig` requires strict increase; isotonic regression only guarantees
# non-decrease, and a flat pair there would make phi non-invertible.
MIN_KNOT_GAP = 1e-3


class WarpError(RuntimeError):
    """Raised when the feature geometry cannot support a warp estimate."""


@dataclass(frozen=True, slots=True)
class WarpFit:
    """The fitted knots plus everything needed to judge them later."""

    method: str
    knots: tuple[float, ...]
    age_min: float
    age_max: float
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def deviation(self) -> float:
        """L2 distance from the identity over the knot grid, in years.

        How much the axis was bent. The control arm is matched on this number.
        """
        return _deviation(self.knots, self.age_min, self.age_max)


# --------------------------------------------------------------------------
# The estimate
# --------------------------------------------------------------------------


def fit_geodesic_warp(
    features: Any,
    ages: Any,
    *,
    age_min: float,
    age_max: float,
    k: int = 15,
    slices: int = 40,
    num_knots: int = 21,
) -> WarpFit:
    """Arc length along the age-ordered trajectory, rescaled onto the age domain.

    ``features`` is ``(N, d)`` and ``ages`` is ``(N,)``. The population is cut
    into ``slices`` equal-count age slices; each slice contributes its medoid,
    and consecutive medoids contribute the shortest path between them on the kNN
    graph. The cumulative sum of those distances is the arc length at the slice's
    median age.

    Equal-count rather than equal-width slices on purpose: the age distribution
    is right-skewed, and equal-width slices would put a handful of images in the
    oldest slices, where the medoid is the least stable and the claim is most
    interesting.
    """
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] != ages.shape[0]:
        raise WarpError(
            f"features {features.shape} and ages {ages.shape} disagree on the sample count"
        )
    if slices < 3:
        raise WarpError(f"need at least 3 age slices to trace a trajectory, got {slices}")
    if features.shape[0] < slices * 2:
        raise WarpError(
            f"{features.shape[0]} samples cannot support {slices} slices; "
            "lower --slices or fit on a larger subset"
        )

    graph, used_k, components = _connected_knn_graph(features, k)

    anchor_ages, medoids = _slice_medoids(features, ages, slices)
    lengths = _arc_lengths(graph, medoids)

    knots = _knots_from_arc_length(
        anchor_ages, lengths, age_min=age_min, age_max=age_max, num_knots=num_knots
    )

    return WarpFit(
        method="geodesic",
        knots=knots,
        age_min=age_min,
        age_max=age_max,
        provenance={
            "n_samples": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "requested_k": int(k),
            "used_k": int(used_k),
            "graph_components": int(components),
            "slices": int(slices),
            "num_knots": int(num_knots),
            "age_observed_min": float(ages.min()),
            "age_observed_max": float(ages.max()),
            "arc_length_total": float(lengths[-1]),
            # The measurement itself, kept rather than reduced to the knots it
            # produced. Without these three the manifold figures would need the
            # fit re-run to be drawn, and a curve nobody can redraw is a curve
            # nobody can check.
            "anchor_ages": [float(a) for a in anchor_ages],
            "arc_lengths": [float(v) for v in lengths],
            "medoid_indices": [int(i) for i in medoids],
        },
    )


def fit_matched_power_warp(
    reference: WarpFit,
    *,
    num_knots: int | None = None,
) -> WarpFit:
    """``phi(a) = age_min + span * t**gamma``, bent as far as ``reference`` is.

    Uses no features. ``gamma`` is solved by bisection so that the L2 distance
    from the identity matches the reference fit's, on the same knot grid, and on
    the same side of the identity.
    """
    age_min, age_max = reference.age_min, reference.age_max
    count = num_knots if num_knots is not None else len(reference.knots)
    target = reference.deviation
    if target <= 0.0:
        raise WarpError("the reference warp is the identity; there is nothing to match")

    grid = _uniform_ages(age_min, age_max, count)
    concave = sum(k - a for k, a in zip(reference.knots, grid, strict=True)) > 0.0

    # gamma < 1 lifts the curve above the identity, gamma > 1 pushes it below.
    # Bracket on the side the reference sits, then bisect: the deviation is
    # monotone in gamma on each side, so a bracket is all that is needed.
    low, high = (0.05, 1.0) if concave else (1.0, 20.0)
    for _ in range(200):
        gamma = 0.5 * (low + high)
        deviation = _deviation(_power_knots(gamma, age_min, age_max, count), age_min, age_max)
        if abs(deviation - target) < 1e-9:
            break
        moved_too_far = deviation > target
        if concave:
            # Smaller gamma bends further from the identity.
            low, high = (gamma, high) if moved_too_far else (low, gamma)
        else:
            low, high = (low, gamma) if moved_too_far else (gamma, high)

    knots = _power_knots(gamma, age_min, age_max, count)
    return WarpFit(
        method="matched-power",
        knots=knots,
        age_min=age_min,
        age_max=age_max,
        provenance={
            "gamma": float(gamma),
            "num_knots": int(count),
            "matched_deviation": float(target),
            "achieved_deviation": float(_deviation(knots, age_min, age_max)),
            "matched_against": reference.provenance,
        },
    )


# --------------------------------------------------------------------------
# Graph, slices, arc length
# --------------------------------------------------------------------------


def _connected_knn_graph(features: Any, k: int) -> tuple[Any, int, int]:
    """Symmetric kNN distance graph, with k raised until it is connected."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import kneighbors_graph

    limit = min(MAX_NEIGHBOURS, features.shape[0] - 1)
    used = max(1, min(k, limit))
    while True:
        graph = kneighbors_graph(features, n_neighbors=used, mode="distance")
        # A path may traverse either direction, so the graph is symmetrised
        # before it is searched. `maximum` keeps the one recorded distance
        # wherever only one of the two directions listed the edge.
        graph = graph.maximum(graph.T)
        count = int(connected_components(graph, directed=False, return_labels=False))
        if count == 1:
            return graph, used, count
        if used >= limit:
            raise WarpError(
                f"the {used}-nearest-neighbour graph still falls into {count} components at "
                f"the ceiling of {limit}; arc length between two of them is undefined. "
                "The feature set is either too small or genuinely disconnected -- inspect it "
                "rather than raising k further."
            )
        used = min(limit, used * 2)


def _slice_medoids(features: Any, ages: Any, slices: int) -> tuple[Any, list[int]]:
    """Median age and feature-space medoid of each equal-count age slice."""
    import numpy as np
    from sklearn.metrics import pairwise_distances

    order = np.argsort(ages, kind="stable")
    parts = np.array_split(order, slices)

    anchor_ages = np.empty(len(parts), dtype=np.float64)
    medoids: list[int] = []
    for position, part in enumerate(parts):
        if part.size == 0:
            raise WarpError(f"age slice {position} is empty; lower --slices")
        block = features[part]
        # Medoid, not mean: the mean of a curved trajectory leaves the manifold,
        # and the arc length is measured between graph nodes that exist. The
        # pairwise matrix is held rather than the (n, n, d) difference tensor,
        # which at d = 2048 is hundreds of megabytes for a single slice.
        distances = pairwise_distances(block).sum(axis=1)
        medoids.append(int(part[int(np.argmin(distances))]))
        anchor_ages[position] = float(np.median(ages[part]))
    return anchor_ages, medoids


def _arc_lengths(graph: Any, medoids: list[int]) -> Any:
    """Cumulative shortest-path distance along consecutive medoids."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra

    lengths = np.zeros(len(medoids), dtype=np.float64)
    for position in range(len(medoids) - 1):
        distances = dijkstra(graph, directed=False, indices=medoids[position])
        step = float(distances[medoids[position + 1]])
        if not math.isfinite(step):
            raise WarpError(
                f"no path between the medoids of age slices {position} and {position + 1}; "
                "the graph reported itself connected, so this is a bug rather than a data issue"
            )
        lengths[position + 1] = lengths[position] + step
    if lengths[-1] <= 0.0:
        raise WarpError("the trajectory has zero total length; the features carry no age signal")
    return lengths


def _knots_from_arc_length(
    anchor_ages: Any,
    lengths: Any,
    *,
    age_min: float,
    age_max: float,
    num_knots: int,
) -> tuple[float, ...]:
    """Rescale arc length onto ``[age_min, age_max]`` and sample it on a knot grid."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from sklearn.isotonic import IsotonicRegression

    anchor_ages = np.asarray(anchor_ages, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)

    # The population does not reach either end of the bin domain -- the dataset
    # spans roughly 4 to 88 years on a [0, 100] axis -- so the curve is carried
    # to the endpoints by the slope of its own first and last segment. Stated
    # here because it is a modelling decision about ages no image supports, not
    # an artifact of the interpolator.
    ages = list(anchor_ages)
    values = list(lengths)
    if ages[0] > age_min:
        slope = (values[1] - values[0]) / (ages[1] - ages[0])
        values.insert(0, values[0] - slope * (ages[0] - age_min))
        ages.insert(0, age_min)
    if ages[-1] < age_max:
        slope = (values[-1] - values[-2]) / (ages[-1] - ages[-2])
        values.append(values[-1] + slope * (age_max - ages[-1]))
        ages.append(age_max)

    ages = np.asarray(ages, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    # A medoid is a noisy anchor, so the raw sequence can dip. Isotonic first,
    # then PCHIP, which preserves the monotonicity it is handed.
    values = IsotonicRegression(increasing=True).fit_transform(ages, values)
    curve = PchipInterpolator(ages, values, extrapolate=True)

    grid = np.asarray(_uniform_ages(age_min, age_max, num_knots), dtype=np.float64)
    sampled = np.asarray(curve(grid), dtype=np.float64)

    span = float(sampled[-1] - sampled[0])
    if span <= 0.0:
        raise WarpError("the rescaled arc length does not increase across the age domain")
    scaled = age_min + (age_max - age_min) * (sampled - sampled[0]) / span

    return _strictly_increasing(scaled, age_min, age_max)


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------


def _uniform_ages(age_min: float, age_max: float, count: int) -> tuple[float, ...]:
    step = (age_max - age_min) / (count - 1)
    return tuple(age_min + step * index for index in range(count))


def _power_knots(gamma: float, age_min: float, age_max: float, count: int) -> tuple[float, ...]:
    span = age_max - age_min
    values = [
        age_min + span * (((age - age_min) / span) ** gamma)
        for age in _uniform_ages(age_min, age_max, count)
    ]
    return _strictly_increasing(values, age_min, age_max)


def _deviation(knots: tuple[float, ...], age_min: float, age_max: float) -> float:
    identity = _uniform_ages(age_min, age_max, len(knots))
    return math.sqrt(sum((k - a) ** 2 for k, a in zip(knots, identity, strict=True)) / len(knots))


def _strictly_increasing(values: Any, age_min: float, age_max: float) -> tuple[float, ...]:
    """Pin the endpoints and push apart any pair that isotonic left equal."""
    result = [float(v) for v in values]
    result[0] = age_min
    result[-1] = age_max
    for index in range(1, len(result)):
        floor = result[index - 1] + MIN_KNOT_GAP
        if result[index] < floor:
            result[index] = floor
    if result[-1] > age_max:
        raise WarpError(
            "the knots cannot be made strictly increasing inside the age domain; "
            f"{len(result)} knots need at least {len(result) * MIN_KNOT_GAP:.4f} years of room"
        )
    result[-1] = age_max
    return tuple(result)


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------


def render_warp_config(
    fit: WarpFit,
    *,
    cell_id: str,
    base: str,
    quantization_max: float,
    num_bins: int,
) -> str:
    """A standalone cell config carrying this warp. Committed, not regenerated.

    ``num_bins`` is emitted rather than inherited: a warped grid needs more bins
    than a uniform one to hold its widest year-gap under ``quantization_max``, so
    a fragment that inherited the reference K could fail to resolve at all.
    """
    knots = ", ".join(f"{value:.6f}" for value in fit.knots)
    provenance = "\n".join(
        f"#   {key}: {value}"
        for key, value in fit.provenance.items()
        # Scalars only. The anchors, the arc lengths and the medoids are the
        # fit's raw geometry: they live in the sidecar, where the manifold
        # figures read them, and as comment lines here they would bury the
        # summary a reader opens this file for.
        if not isinstance(value, (dict, list, tuple))
    )
    return f"""\
# Age warp fitted by `panocnn fit-warp --method {fit.method}`.
#
# phi sampled on {len(fit.knots)} uniformly spaced ages across
# [{fit.age_min}, {fit.age_max}]. Committed rather than regenerated at run time:
# the knots are part of this cell's identity hash, so a refitted warp is a
# different experiment and says so.
#
# Fit provenance:
{provenance}
#   deviation_from_identity: {fit.deviation:.6f}

_base_: {base}

id: {cell_id}

model:
  bins:
    num_bins: {num_bins}
    warp:
      kind: piecewise_linear
      quantization_max: {quantization_max}
      knots: [{knots}]
"""


def render_warp_sweep(
    geodesic: WarpFit,
    control: WarpFit,
    *,
    num_bins: int,
    quantization_max: float,
    base: str,
) -> str:
    """The three-cell sweep, written from the fits rather than transcribed.

    All three cells share ``num_bins``, including the unwarped reference. They
    have to: a warped grid needs more bins than a uniform one to keep its widest
    gap under ``quantization_max``, and letting only the warped arms carry that
    increase would confound the warp with the bin count that A1 already ablated.
    The reference is therefore its own training cell rather than a reuse of
    ``M2_dldl_fixed``, unless the fitted warp is mild enough that ``num_bins``
    comes out at the reference K of 201.
    """
    geodesic_knots = ", ".join(f"{value:.6f}" for value in geodesic.knots)
    control_knots = ", ".join(f"{value:.6f}" for value in control.knots)
    gamma = control.provenance.get("gamma")
    return f"""\
# M4 -- a bin grid uniform in a warped age coordinate rather than in years.
#
# GENERATED by `panocnn emit-warp-sweep`. The knots below are the fit, not
# a copy of it; refitting rewrites this file and every cell id keeps its meaning
# only because the knots are hashed into it.
#
# Registered question: the adaptive width failed as a per-case ambiguity signal
# while tracking chronological age almost perfectly, and the predicted interval
# is too narrow in the oldest decile and too wide in the youngest. Both follow if
# dental evidence is compressed in years at the old end, in which case a constant
# width in years is a misspecification rather than a failure to learn.
#
# M4_ctl is the control and carries no features: it bends the axis by the same L2
# distance from the identity as the geodesic fit ({geodesic.deviation:.4f} years,
# gamma = {gamma}) and differs from it only in shape. A result that M4_ctl
# reproduces is a result about non-uniform grids, not about geometry.
#
# The primary outcome is interval calibration per age decile, not MAE. An MAE
# that does not move is a valid result here.

sweep:
  id: M4_warp
  layer: ablation
  protocol: A
  base: {base}
  reference_cell: M4_ref
  declared_factor: warp
  significance: descriptive_only
  stages: [train, predict, evaluate]

  cells:
    - id: M4_ref
      overrides:
        model.bins.num_bins: {num_bins}
    - id: M4_geo
      overrides:
        model.bins.num_bins: {num_bins}
        model.bins.warp.kind: piecewise_linear
        model.bins.warp.quantization_max: {quantization_max}
        model.bins.warp.knots: [{geodesic_knots}]
    - id: M4_ctl
      overrides:
        model.bins.num_bins: {num_bins}
        model.bins.warp.kind: piecewise_linear
        model.bins.warp.quantization_max: {quantization_max}
        model.bins.warp.knots: [{control_knots}]

  report:
    table: ablation_M4
"""


def load_fits(directory: str | Path) -> dict[int | None, dict[str, WarpFit]]:
    """Every fit under ``directory``, keyed by fold and then by method.

    Reads the sidecars rather than the config fragments, because the sidecar is
    what carries the fold and the provenance. A directory holding one geodesic
    fit and its control comes back as ``{None: {...}}`` under Protocol A and as
    ``{0: {...}, 1: {...}, ...}`` under Protocol B.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise WarpError(f"no warp directory at {directory}; run `panocnn fit-warp` first")

    found: dict[int | None, dict[str, WarpFit]] = {}
    for sidecar in sorted(directory.glob("*.json")):
        fit = _load_fit(sidecar)
        fold = fit.provenance.get("fold")
        fold = None if fold is None else int(fold)
        bucket = found.setdefault(fold, {})
        if fit.method in bucket:
            raise WarpError(
                f"{directory} holds two {fit.method} fits for fold {fold}; a fold has one "
                "axis, so one of them is stale -- delete it rather than guessing"
            )
        bucket[fit.method] = fit

    if not found:
        raise WarpError(f"{directory} holds no warp sidecars")

    for fold, bucket in sorted(found.items(), key=lambda kv: (kv[0] is not None, kv[0])):
        missing = {"geodesic", "matched-power"} - set(bucket)
        if missing:
            where = "protocol A" if fold is None else f"fold {fold}"
            raise WarpError(
                f"{where} is missing its {', '.join(sorted(missing))} fit. The control is "
                "not optional: without it an effect cannot be told apart from what any "
                "non-uniform grid would have produced."
            )
    return found


def _shared_bin_count(
    fits: dict[int | None, dict[str, WarpFit]], start: int, quantization_max: float
) -> int:
    """The one bin count every cell of the sweep uses.

    The widest gap over every fitted axis decides it, so the arms and the folds
    are one configuration in every respect but the axis itself. A fold that chose
    its own count would make the out-of-fold set a pool of configurations, and an
    arm that chose its own would confound the warp with the bin count A1 ablated.
    """
    return max(
        _bins_for(fit, start, quantization_max)
        for bucket in fits.values()
        for fit in bucket.values()
    )


def _knots_yaml(fit: WarpFit) -> str:
    return ", ".join(f"{value:.6f}" for value in fit.knots)


def _warp_overrides(fit: WarpFit, num_bins: int, quantization_max: float, indent: str) -> str:
    return (
        f"{indent}model.bins.num_bins: {num_bins}\n"
        f"{indent}model.bins.warp.kind: piecewise_linear\n"
        f"{indent}model.bins.warp.quantization_max: {quantization_max}\n"
        f"{indent}model.bins.warp.knots: [{_knots_yaml(fit)}]"
    )


def render_warp_oof_sweep(
    fits: dict[int | None, dict[str, WarpFit]],
    *,
    num_bins: int,
    quantization_max: float,
    base: str,
    expect_n: int = 5202,
) -> str:
    """The fifteen-cell Protocol B sweep, written from the per-fold fits.

    Explicit cells rather than a matrix: each fold carries its own axis, and a
    cross product cannot vary the knots with the fold. The ``fields`` entry is
    what a matrix cell would have been given for free, and is what the out-of-fold
    aggregation groups on.
    """
    folds = sorted(fold for fold in fits if fold is not None)
    if len(folds) != len(fits):
        raise WarpError(
            "a Protocol B sweep needs one fit per fold; the directory also holds a fit "
            "with no fold recorded, which belongs to Protocol A"
        )

    deviations = ", ".join(f"fold {k}: {fits[k]['geodesic'].deviation:.4f}" for k in folds)
    lines = [
        f"""\
# M4 out-of-fold -- a bin grid uniform in a warped age coordinate, five folds.
#
# GENERATED by `panocnn emit-warp-sweep --protocol B`. The knots below are the
# fits themselves; refitting rewrites this file.
#
# THE AXIS IS FITTED PER FOLD, and that is the whole reason this sweep is written
# out cell by cell instead of as a matrix. Fold k is evaluated on the images it
# held out. An axis fitted once over Protocol A's training subset was shaped by
# roughly four fifths of every fold's held-out set through those images' ages, so
# each fold's warp comes from that fold's own model over that fold's own training
# subset -- the rule the distillation campaign applies to its teachers.
#
# Distance from the identity, per fold: {deviations}.
#
# All fifteen cells share one bin count. A fold that chose its own would make the
# out-of-fold concatenation a pool of configurations; an arm that chose its own
# would confound the warp with the bin count A1 already ablated.
#
# Descriptive only. M4 is not one of the two pre-registered comparisons, so no
# verdict attaches to anything here and the readings go to `report-exploratory`.
# The primary outcome is interval calibration per age group, not MAE.

sweep:
  id: M4_warp_oof
  layer: protocol_b
  protocol: B
  base: {base}
  common_config: configs/protocol_b.yaml
  reference_cell: m4_ref_fold0
  declared_factor: warp
  significance: descriptive_only
  stages: [train, predict]

  fold_matched: true

  aggregate:
    kind: oof_concat
    group_by: _model
    expect_n: {expect_n}

  cells:"""
    ]

    for fold in folds:
        lines.append(f"""    - id: m4_ref_fold{fold}
      fields: {{_model: m4_ref}}
      overrides:
        split.fold: {fold}
        model.bins.num_bins: {num_bins}""")
    for arm, method in (("geo", "geodesic"), ("ctl", "matched-power")):
        for fold in folds:
            overrides = _warp_overrides(
                fits[fold][method], num_bins, quantization_max, " " * 8
            )
            lines.append(f"""    - id: m4_{arm}_fold{fold}
      fields: {{_model: m4_{arm}}}
      overrides:
        split.fold: {fold}
{overrides}""")

    return "\n".join(lines) + "\n"


def run_emit_warp_sweep(
    cfg: Any,
    *,
    warps_dir: str | Path,
    out: str | Path,
    protocol: str = "A",
    base: str = "configs/models/m2_dldl_fixed.yaml",
    expect_n: int = 5202,
) -> Path:
    """Assemble the sweep from every fit under ``warps_dir``.

    Separate from fitting because a sweep needs every arm of every fold and one
    invocation of ``fit-warp`` produces exactly one axis.
    """
    bins = cfg.model.bins
    bound = bins.warp.quantization_max
    fits = load_fits(warps_dir)
    num_bins = _shared_bin_count(fits, bins.num_bins, bound)

    if protocol == "A":
        if set(fits) != {None}:
            raise WarpError(
                "a Protocol A sweep expects fits with no fold recorded; "
                f"{warps_dir} holds folds {sorted(f for f in fits if f is not None)}"
            )
        text = render_warp_sweep(
            fits[None]["geodesic"],
            fits[None]["matched-power"],
            num_bins=num_bins,
            quantization_max=bound,
            base=base,
        )
    elif protocol == "B":
        text = render_warp_oof_sweep(
            fits,
            num_bins=num_bins,
            quantization_max=bound,
            base=base,
            expect_n=expect_n,
        )
    else:  # pragma: no cover - argparse constrains this
        raise WarpError(f"unknown protocol {protocol!r}")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def _bins_for(fit: WarpFit, num_bins: int, quantization_max: float) -> int:
    """Smallest bin count on the doubling ladder keeping ``fit``'s widest gap in bound.

    Probes are built with the bound disabled, because a probe that violated it
    would raise in the validator before its gap could be read.
    """
    from ..config import BinsConfig, WarpConfig

    unbounded = WarpConfig(
        kind="piecewise_linear", knots=fit.knots, quantization_max=float("inf")
    )
    candidate = num_bins
    for _ in range(12):
        probe = BinsConfig(
            num_bins=candidate,
            age_min=fit.age_min,
            age_max=fit.age_max,
            warp=unbounded,
        )
        if probe.max_gap <= quantization_max:
            return candidate
        candidate = candidate * 2 - 1
    raise WarpError(
        f"no bin count up to {candidate} keeps the widest gap of this warp under "
        f"{quantization_max} years; the fit is too steep to discretise at this bound"
    )


def run_fit_warp(
    cfg: Any,
    *,
    run_dir: str | Path,
    out: str | Path,
    subset: str = "train",
    method: str = "geodesic",
    k: int = 15,
    slices: int = 40,
    num_knots: int = 21,
    reference: str | Path | None = None,
    cell_id: str | None = None,
    base: str = "configs/models/m2_dldl_fixed.yaml",
    figure: bool = True,
) -> Path:
    """Fit one warp and write the config fragment, its sidecar and its diagnostic.

    Assembling the sweep is a separate step (:func:`run_emit_warp_sweep`), because
    a sweep needs every arm of every fold and a fit produces one.
    """
    from ..utils import sha256_file, write_json
    from .explain import features_path, read_features

    run_dir = Path(run_dir)
    out = Path(out)
    bins = cfg.model.bins
    age_min, age_max = bins.age_min, bins.age_max

    reference_fit: WarpFit | None = None
    if method == "geodesic":
        path = features_path(run_dir, subset)
        ids, features, ages = read_features(path)
        fit = fit_geodesic_warp(
            features,
            ages,
            age_min=age_min,
            age_max=age_max,
            k=k,
            slices=slices,
            num_knots=num_knots,
        )
        fit.provenance["features_file"] = str(path)
        fit.provenance["features_sha256"] = sha256_file(path)
        fit.provenance["subset"] = subset
        # Index into the feature file is only meaningful beside that file; the id
        # survives a resample and names an actual radiograph.
        fit.provenance["medoid_ids"] = [
            ids[i] for i in fit.provenance.get("medoid_indices", [])
        ]
        # Which fold this axis belongs to, from the config that produced the
        # features. `None` under Protocol A. The sweep assembler pairs an arm
        # with its control on this rather than on a filename.
        fit.provenance["fold"] = cfg.split.fold
    elif method == "matched-power":
        if reference is None:
            raise WarpError(
                "--method matched-power needs --reference pointing at the geodesic fit's "
                "sidecar; the control is matched to it and cannot be defined alone"
            )
        reference_fit = _load_fit(reference)
        fit = fit_matched_power_warp(reference_fit, num_knots=num_knots)
        # The control belongs to whichever fold its reference does, not to
        # whatever fold the config passed here happens to name.
        fit.provenance["fold"] = reference_fit.provenance.get("fold")
    else:  # pragma: no cover - argparse constrains this
        raise WarpError(f"unknown warp method {method!r}")

    text = render_warp_config(
        fit,
        cell_id=cell_id or out.stem,
        base=base,
        quantization_max=bins.warp.quantization_max,
        num_bins=_bins_for(fit, bins.num_bins, bins.warp.quantization_max),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")

    write_json(
        out.with_suffix(".json"),
        {
            "method": fit.method,
            "knots": list(fit.knots),
            "age_min": fit.age_min,
            "age_max": fit.age_max,
            "deviation_from_identity": fit.deviation,
            "provenance": fit.provenance,
        },
    )

    if figure:
        _draw_warp(fit, out.with_suffix(".pdf"))

    return out


def _load_fit(path: str | Path) -> WarpFit:
    from ..utils import read_json

    data = read_json(path)
    return WarpFit(
        method=str(data["method"]),
        knots=tuple(float(v) for v in data["knots"]),
        age_min=float(data["age_min"]),
        age_max=float(data["age_max"]),
        provenance=dict(data.get("provenance", {})),
    )


def _draw_warp(fit: WarpFit, path: Path) -> Path:
    """phi against the identity, and its slope. A diagnostic, not a thesis figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    grid = np.asarray(_uniform_ages(fit.age_min, fit.age_max, len(fit.knots)))
    knots = np.asarray(fit.knots)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(grid, knots, marker="o", markersize=3)
    axes[0].plot(grid, grid, linestyle="--", linewidth=1, color="grey")
    axes[0].set_xlabel("usia kronologis (tahun)")
    axes[0].set_ylabel(r"$\varphi(a)$")
    axes[0].set_title(f"{fit.method}, deviasi {fit.deviation:.3f}")
    axes[0].grid(alpha=0.3)

    slope = np.gradient(knots, grid)
    axes[1].plot(grid, slope, marker="o", markersize=3)
    axes[1].axhline(1.0, linestyle="--", linewidth=1, color="grey")
    axes[1].set_xlabel("usia kronologis (tahun)")
    axes[1].set_ylabel(r"$d\varphi/da$")
    axes[1].set_title("laju sumbu terwarp")
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path
