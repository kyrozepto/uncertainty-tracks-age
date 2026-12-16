"""The campaign read back as groups of arms, not as a directory of runs.

Every figure in :mod:`panocnn.eval.figures` that spans more than one cell -- the
forest of intervals, the ablation panels, the seed spread, the per-fold dots --
needs to know which runs belong together and what varies between them. That
grouping already exists in three places, and none of them is a naming
convention:

* ``isolation.json`` records a cell's reference, its declared factor, and the
  dotted keys whose values differ, with the reference's value beside the cell's.
  An ablation panel's x axis is exactly that value, so it is read rather than
  parsed out of a cell id.
* ``manifest.json`` records the seed and the split fold.
* ``config.snapshot.yaml`` is the whole resolved configuration, which is what
  lets two runs be recognised as the same experiment under a different seed --
  the property that defines a seed-variance group and that no id prefix can
  establish.

So this module never parses a cell id for meaning. That matters more than it
sounds: ``A1_K401`` and ``R4_seed1337`` are the same configuration up to the
seed, and only the snapshot says so.

Everything degrades. A run directory holding nothing but ``predictions_*.csv``
still appears in the forest and in the cumulative-error figure; it simply
contributes to no group that needs a factor, a seed, or a fold.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils import read_json

__all__ = [
    "FACTOR_AXIS",
    "FACTOR_TITLES",
    "Arm",
    "AblationGroup",
    "SeedGroup",
    "FoldGroup",
    "ablation_groups",
    "seed_groups",
    "fold_groups",
    "config_identity",
    "run_seed",
    "run_fold",
]

# Which dotted key carries the level a factor should be plotted against, and how
# that axis is labelled in the thesis. ``None`` marks a factor with no numeric
# level -- augmentation is on or off, and a bar chart is the honest form for it.
#
# Resolution varies three keys at once (height, width, and the cache directory
# derived from them), which is legitimate and is why ``FACTOR_MAP`` maps all
# three to one factor. The axis takes the height, because the arms scale both
# dimensions together and a single number keeps the panel readable; the label
# on each point still carries the full geometry.
FACTOR_AXIS: dict[str, tuple[str | None, str]] = {
    "bins": ("model.bins.num_bins", "Jumlah bin $K$"),
    "sigma_fixed": ("model.sigma.value", r"Lebar tetap $\sigma$ (tahun)"),
    "sigma_max": ("model.sigma.max", r"Batas atas $\sigma_{\mathrm{maks}}$ (tahun)"),
    "resolution": ("data.image_height", "Tinggi citra masukan (piksel)"),
    "augmentation": (None, "Augmentasi"),
    "sigma_mode": (None, "Mode lebar"),
    "backbone": (None, "Backbone"),
}

# What a panel of that factor is called in the thesis. The sweep group code is
# carried too, because chapter four refers to the arms by it and a figure that
# says "bins" makes the reader map it back themselves.
FACTOR_TITLES: dict[str, str] = {
    "bins": "A1 -- jumlah bin",
    "sigma_fixed": "A2 -- lebar tetap",
    "sigma_max": "A3 -- batas atas lebar",
    "resolution": "A4 -- resolusi masukan",
    "augmentation": "A5 -- augmentasi",
    "sigma_mode": "Mode lebar distribusi",
    "backbone": "Backbone",
}

# Keys that make two runs different runs rather than different experiments. A
# seed group is a set of runs identical once these are dropped.
_IDENTITY_IGNORED = ("id", "seed", "split.fold", "paths.", "logging.")


@dataclass(frozen=True, slots=True)
class Arm:
    """One point on an ablation panel."""

    run_id: str
    level: float | None
    label: str
    is_reference: bool = False
    confounded: bool = False


@dataclass(frozen=True, slots=True)
class AblationGroup:
    """Every arm that varies one declared factor, including its reference."""

    factor: str
    key: str | None
    axis_label: str
    title: str
    reference_id: str
    arms: tuple[Arm, ...]

    @property
    def is_numeric(self) -> bool:
        """Whether the arms sit on a real axis or are separate categories."""
        return self.key is not None and all(a.level is not None for a in self.arms)


@dataclass(frozen=True, slots=True)
class SeedGroup:
    """Runs of one configuration under different seeds."""

    identity: str
    label: str
    runs: tuple[tuple[int | None, str], ...]  # (seed, run_id), seed-ordered


@dataclass(frozen=True, slots=True)
class FoldGroup:
    """One model's per-fold runs under Protocol B, and the pooled table if built."""

    model: str
    folds: tuple[tuple[int, str], ...]  # (fold, run_id), fold-ordered
    oof_run_id: str | None = None


# --------------------------------------------------------------------------
# Reading one run directory
# --------------------------------------------------------------------------


def _manifest(runs_dir: Path, run_id: str) -> dict[str, Any]:
    path = runs_dir / run_id / "manifest.json"
    return read_json(path) if path.is_file() else {}


def run_seed(runs_dir: str | Path, run_id: str) -> int | None:
    """The seed this run trained under, or None where no manifest survived."""
    seed = _manifest(Path(runs_dir), run_id).get("seed")
    return int(seed) if isinstance(seed, int) else None


def run_fold(runs_dir: str | Path, run_id: str) -> int | None:
    """The Protocol B fold index, or None for a Protocol A run."""
    split = _manifest(Path(runs_dir), run_id).get("split") or {}
    fold = split.get("fold")
    return int(fold) if isinstance(fold, int) else None


def config_identity(runs_dir: str | Path, run_id: str) -> str | None:
    """A digest of the resolved config with seed, fold and paths dropped.

    Two runs share it exactly when they are the same experiment trained twice,
    which is what a seed-variance group is. Returns None when the snapshot is
    absent -- an unidentified run joins no group rather than joining the wrong
    one.
    """
    import hashlib

    path = Path(runs_dir) / run_id / "config.snapshot.yaml"
    if not path.is_file():
        return None

    from ..utils import read_yaml

    try:
        snapshot = read_yaml(path)
    except Exception:  # noqa: BLE001 - an unreadable snapshot is not this call's error
        return None

    flat = _flatten(snapshot)
    kept = {
        key: value
        for key, value in sorted(flat.items())
        if not any(key == i or key.startswith(i) for i in _IDENTITY_IGNORED)
    }
    payload = "\n".join(f"{k}={v!r}" for k, v in kept.items())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def snapshot_value(runs_dir: str | Path, run_id: str, key: str) -> Any:
    """One dotted key from a run's resolved config, or None when it cannot be read.

    Per-cell figures need the run's own settings rather than a campaign-wide
    default: the A3 arms train under ceilings of 3 and 8, and a histogram drawn
    against 5 shades the wrong band and reports the wrong saturation fraction.
    """
    path = Path(runs_dir) / run_id / "config.snapshot.yaml"
    if not path.is_file():
        return None

    from ..utils import read_yaml

    try:
        snapshot = read_yaml(path)
    except Exception:  # noqa: BLE001 - an unreadable snapshot is not this call's error
        return None
    return _flatten(snapshot).get(key)


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    if isinstance(data, Mapping):
        for key, value in data.items():
            flat.update(_flatten(value, f"{prefix}{key}."))
        return flat
    flat[prefix.rstrip(".")] = data
    return flat


# --------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------


def ablation_groups(
    runs: Mapping[str, Any], *, include_confounded: bool = True
) -> list[AblationGroup]:
    """One group per declared factor, assembled from the isolation reports.

    The reference arm is included at its own level, read from the reference side
    of the recorded diff. That is what makes the panel a curve rather than a set
    of deltas: an ablation whose reference is missing from the x axis cannot show
    an optimum sitting on the reference itself, which is A1's registered
    hypothesis (ch03:1375-1396).
    """
    by_factor: dict[str, dict[str, Any]] = {}

    for run_id, run in runs.items():
        isolation = getattr(run, "isolation", None)
        if not isolation:
            continue
        factor = isolation.get("declared_factor")
        reference_id = isolation.get("reference_id")
        if not factor or not reference_id or reference_id == run_id:
            continue
        if reference_id not in runs:
            continue
        confounded = isolation.get("status") == "confounded"
        if confounded and not include_confounded:
            continue

        group = by_factor.setdefault(
            factor, {"reference_id": reference_id, "arms": {}, "reference_level": None}
        )
        key, _ = FACTOR_AXIS.get(factor, (None, factor))
        diff = isolation.get("diff") or {}

        level, label = _level_from_diff(diff, key, side=1)
        group["arms"][run_id] = Arm(
            run_id=run_id, level=level, label=label, confounded=confounded
        )
        if group["reference_level"] is None:
            group["reference_level"] = _level_from_diff(diff, key, side=0)

    groups: list[AblationGroup] = []
    for factor, payload in sorted(by_factor.items()):
        key, axis_label = FACTOR_AXIS.get(factor, (None, factor))
        reference_id = payload["reference_id"]
        level, label = payload["reference_level"] or (None, "referensi")
        arms = dict(payload["arms"])
        arms[reference_id] = Arm(
            run_id=reference_id, level=level, label=label, is_reference=True
        )
        ordered = sorted(
            arms.values(),
            key=lambda a: (a.level is None, a.level if a.level is not None else 0.0, a.run_id),
        )
        groups.append(
            AblationGroup(
                factor=factor,
                key=key,
                axis_label=axis_label,
                title=FACTOR_TITLES.get(factor, factor),
                reference_id=reference_id,
                arms=tuple(ordered),
            )
        )
    return groups


def _level_from_diff(
    diff: Mapping[str, Any], key: str | None, *, side: int
) -> tuple[float | None, str]:
    """The value of the axis key on one side of a recorded difference.

    ``side`` is 0 for the reference and 1 for the cell, matching the order
    ``diff_configs`` writes. A factor with no numeric axis key falls back to
    rendering every changed value, which is how the augmentation arm gets a
    legible category label instead of a number.
    """
    if key and key in diff:
        pair = diff[key]
        value = pair[side] if isinstance(pair, (list, tuple)) and len(pair) > side else None
        return _as_level(value), _as_label(value)

    parts = []
    for name in sorted(diff):
        pair = diff[name]
        value = pair[side] if isinstance(pair, (list, tuple)) and len(pair) > side else None
        parts.append(f"{name.rsplit('.', 1)[-1]}={_as_label(value)}")
    return None, ", ".join(parts) if parts else "referensi"


def _as_level(value: Any) -> float | None:
    if isinstance(value, bool):  # bool is an int; a switch is not a level
        return None
    return float(value) if isinstance(value, (int, float)) else None


def _as_label(value: Any) -> str:
    if isinstance(value, bool):
        return "aktif" if value else "nonaktif"
    if isinstance(value, float) and value.is_integer():
        return f"{value:g}"
    return str(value)


def seed_groups(
    runs_dir: str | Path, runs: Iterable[str], *, min_size: int = 2
) -> list[SeedGroup]:
    """Runs of one configuration under different seeds.

    Grouped on the config snapshot with the seed dropped, so ``A1_K401`` and the
    two ``R4`` arms land in one group -- which is the whole point of R4, and
    something no id prefix would have recovered (see r4_seed_variance_k401.yaml).

    Protocol B runs are excluded outright. The fold index is dropped from the
    identity on purpose -- five folds of one model are one experiment -- so
    leaving them in would collect five runs of the same seed and report their
    fold-to-fold spread as run-to-run noise. Those are different quantities, and
    the fold figure is where the second one belongs.
    """
    runs_dir = Path(runs_dir)
    buckets: dict[str, list[tuple[int | None, str]]] = {}

    for run_id in runs:
        if run_fold(runs_dir, run_id) is not None:
            continue
        identity = config_identity(runs_dir, run_id)
        if identity is None:
            continue
        buckets.setdefault(identity, []).append((run_seed(runs_dir, run_id), run_id))

    groups = []
    for identity, members in sorted(buckets.items()):
        seeds = {seed for seed, _ in members}
        if len(members) < min_size or len(seeds) < min_size:
            continue
        ordered = tuple(sorted(members, key=lambda m: (m[0] is None, m[0] or 0, m[1])))
        groups.append(
            SeedGroup(identity=identity, label=_shared_label(ordered), runs=ordered)
        )
    return groups


def _shared_label(members: Sequence[tuple[int | None, str]]) -> str:
    """Name a seed group by the longest run-id prefix its members share.

    Cosmetic and only cosmetic: the grouping itself came from the snapshots.
    """
    ids = [run_id for _, run_id in members]
    prefix = ids[0]
    for other in ids[1:]:
        while prefix and not other.startswith(prefix):
            prefix = prefix[:-1]
    return prefix.rstrip("_ ") or ids[0]


def fold_groups(runs_dir: str | Path, runs: Mapping[str, Any]) -> list[FoldGroup]:
    """Per-fold runs grouped per model, with the pooled table where it exists.

    The fold index comes from the manifest. The model comes from the run id with
    its ``_fold<k>`` suffix removed, which is the one place a name is read -- the
    fold matrix builds those ids from ``cell_id: "{_model}_fold{split_fold}"``,
    so the suffix is generated rather than typed.
    """
    runs_dir = Path(runs_dir)
    buckets: dict[str, dict[int, str]] = {}

    for run_id in runs:
        stem, marker, tail = run_id.rpartition("_fold")
        if not marker or not tail.isdigit():
            continue
        fold = run_fold(runs_dir, run_id)
        buckets.setdefault(stem, {})[int(tail) if fold is None else fold] = run_id

    groups = []
    for model, folds in sorted(buckets.items()):
        oof_id = f"oof_{model}"
        groups.append(
            FoldGroup(
                model=model,
                folds=tuple(sorted(folds.items())),
                oof_run_id=oof_id if oof_id in runs else None,
            )
        )
    return groups
