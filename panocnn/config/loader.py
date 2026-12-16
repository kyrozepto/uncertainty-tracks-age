"""Resolve YAML + CLI overrides into a validated :class:`ExperimentConfig`.

Resolution order:

1. Follow the ``_base_`` chain and deep-merge, child wins.
2. Apply dotted ``a.b.c=value`` overrides from the command line.
3. Convert the merged mapping into the dataclass tree. Unknown keys raise --
   a typo in a sweep file must not silently train the reference configuration.
4. Hash and snapshot.

Values are coerced using the **dataclass field annotation**, not by guessing at
the string. Type-directed coercion is what lets ``model.backbone.timm_name`` hold
a dotted timm identifier and ``train.optim.lr_head`` hold ``1e-3`` without either
being misread.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

from ..utils import canonical_json, read_yaml, sha256_bytes, write_yaml
from .schema import ExperimentConfig

__all__ = [
    "ConfigError",
    "resolve",
    "from_dict",
    "to_dict",
    "config_hash",
    "snapshot",
    "flatten",
    "apply_overrides",
    "parse_override",
]

BASE_KEY = "_base_"

# Excluded from the identity hash: two runs of the same experiment on different
# machines, with different W&B names, are the same experiment.
# Excluded from the experiment's identity: where it ran, what it was called, and
# how its input pipeline was fed. `data.num_workers` and `data.pin_memory` decide
# how fast samples reach the GPU and nothing about which samples, in what order,
# or what the model does with them -- so tuning them for a 4-vCPU Kaggle session
# must not make the same cell hash as a different experiment.
HASH_EXCLUDED_PREFIXES = (
    "logging.",
    "paths.",
    "id",
    "reference_config",
    "data.num_workers",
    "data.pin_memory",
)


class ConfigError(ValueError):
    """Raised for any malformed or non-conforming configuration."""


# --------------------------------------------------------------------------
# YAML loading and _base_ inheritance
# --------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def load_raw(path: str | Path, *, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML file and splice in its ``_base_`` chain."""
    path = Path(path).resolve()
    if path in _seen:
        chain = " -> ".join(p.name for p in (*_seen, path))
        raise ConfigError(f"circular _base_ chain: {chain}")
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    data = read_yaml(path)
    base_ref = data.pop(BASE_KEY, None)
    if base_ref is None:
        return data

    refs = [base_ref] if isinstance(base_ref, str) else list(base_ref)
    merged: dict[str, Any] = {}
    for ref in refs:
        candidate = (path.parent / ref).resolve()
        if not candidate.is_file():
            # Also allow a path relative to the repo root, so sweep files can
            # name "configs/models/..." regardless of their own location.
            candidate = (_repo_root() / ref).resolve()
        merged = _deep_merge(merged, load_raw(candidate, _seen=(*_seen, path)))
    return _deep_merge(merged, data)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------
# Dotted overrides
# --------------------------------------------------------------------------


def parse_override(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise ConfigError(f"override {item!r} is not of the form key.path=value")
    key, _, value = item.partition("=")
    key = key.strip()
    if not key:
        raise ConfigError(f"override {item!r} has an empty key")
    return key, value.strip()


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` strings onto a nested mapping.

    Values stay as strings here; coercion happens in :func:`from_dict`, where the
    target annotation is known.
    """
    result = dict(data)
    for item in overrides:
        key, value = parse_override(item)
        parts = key.split(".")
        cursor = result
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {} if nxt is None else dict(nxt) if isinstance(nxt, Mapping) else {}
            cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = value
    return result


# --------------------------------------------------------------------------
# Type-directed coercion
# --------------------------------------------------------------------------

_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0"}
_NULL = {"none", "null", "~", ""}


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        optional = len(args) != len(get_args(annotation))
        if len(args) == 1:
            return args[0], optional
        return annotation, optional
    return annotation, False


def _coerce(value: Any, annotation: Any, path: str) -> Any:
    annotation, optional = _unwrap_optional(annotation)

    if value is None:
        if optional:
            return None
        raise ConfigError(f"{path}: null is not allowed for type {_name(annotation)}")

    if isinstance(value, str) and optional and value.strip().lower() in _NULL:
        return None

    origin = get_origin(annotation)

    if origin is Literal:
        allowed = get_args(annotation)
        text = value if isinstance(value, str) else value
        if text in allowed:
            return text
        raise ConfigError(f"{path}: expected one of {list(allowed)}, got {value!r}")

    if origin in (tuple, list) or annotation in (tuple, list):
        return _coerce_sequence(value, annotation, path)

    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping for {_name(annotation)}, got {value!r}")
        return _build(annotation, value, path)

    if annotation is bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise ConfigError(f"{path}: expected a boolean, got {value!r}")

    if annotation is int:
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected an int, got a bool")
        try:
            if isinstance(value, str):
                return int(value.strip(), 10)
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{path}: expected an int, got {value!r}") from None

    if annotation is float:
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{path}: expected a float, got {value!r}") from None

    if annotation is str:
        if isinstance(value, (Mapping, list, tuple)):
            raise ConfigError(f"{path}: expected a string, got {type(value).__name__}")
        return str(value)

    if annotation is Any:
        return value

    raise ConfigError(f"{path}: unsupported annotation {_name(annotation)}")


def _coerce_sequence(value: Any, annotation: Any, path: str) -> tuple[Any, ...]:
    items = _as_sequence(value, path)
    args = get_args(annotation)

    if not args:
        return tuple(items)

    # tuple[X, ...] -- homogeneous, variable length.
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_coerce(item, args[0], f"{path}[{i}]") for i, item in enumerate(items))

    # tuple[X, Y] -- fixed length.
    if len(items) != len(args):
        raise ConfigError(f"{path}: expected {len(args)} items, got {len(items)}")
    return tuple(
        _coerce(item, arg, f"{path}[{i}]")
        for i, (item, arg) in enumerate(zip(items, args, strict=True))
    )


def _as_sequence(value: Any, path: str) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        if not text:
            return []
        return [part.strip() for part in text.split(",")]
    raise ConfigError(f"{path}: expected a sequence, got {value!r}")


def _name(annotation: Any) -> str:
    return getattr(annotation, "__name__", str(annotation))


def _build(cls: type, data: Mapping[str, Any], path: str = "") -> Any:
    fields = {f.name: f for f in dataclasses.fields(cls)}

    unknown = sorted(set(data) - set(fields))
    if unknown:
        prefix = f"{path}." if path else ""
        known = ", ".join(sorted(fields))
        raise ConfigError(
            f"unknown config key(s) {', '.join(prefix + k for k in unknown)}; "
            f"{_name(cls)} accepts: {known}"
        )

    kwargs: dict[str, Any] = {}
    hints = _resolved_hints(cls)
    for name, value in data.items():
        child = f"{path}.{name}" if path else name
        kwargs[name] = _coerce(value, hints[name], child)

    try:
        return cls(**kwargs)
    except ValueError as exc:  # invariant violations from __post_init__
        where = f" in {path}" if path else ""
        raise ConfigError(f"{_name(cls)}{where}: {exc}") from None


def _resolved_hints(cls: type) -> dict[str, Any]:
    import typing

    from .. import config as _config_pkg  # noqa: F401  (namespace for get_type_hints)
    from . import schema

    return typing.get_type_hints(cls, vars(schema))


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def from_dict(data: Mapping[str, Any]) -> ExperimentConfig:
    """Build a validated config tree from a nested mapping."""
    return _build(ExperimentConfig, data)


def to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Plain nested mapping. Tuples become lists so YAML and JSON round-trip."""
    return _plain(dataclasses.asdict(cfg))


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def resolve(path: str | Path, overrides: Sequence[str] = ()) -> ExperimentConfig:
    """Load ``path``, apply ``overrides``, and validate."""
    raw = load_raw(path)
    raw = apply_overrides(raw, overrides)
    return from_dict(raw)


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a nested mapping to dotted leaf keys. Used by hashing and isolation."""
    if isinstance(data, ExperimentConfig) or dataclasses.is_dataclass(data):
        data = _plain(dataclasses.asdict(data))
    flat: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            child = f"{prefix}.{key}" if prefix else key
            flat.update(flatten(value, child))
    else:
        flat[prefix] = data
    return flat


def config_hash(cfg: ExperimentConfig) -> str:
    """Content hash identifying the experiment, ignoring where and how it ran.

    Excludes ``logging.*``, ``paths.*``, ``id`` and ``reference_config`` so the
    same cell run locally and on Kaggle hashes identically.

    An inactive age warp is excluded too. ``model.bins.warp`` describes a
    reparametrisation of the bin grid; under ``kind='none'`` its knots are
    required to be empty and ``quantization_max`` constrains nothing, so the cell
    is the same experiment it was before the field existed. Keeping it in the
    hash would have re-identified every cell already reported in Chapter IV.
    A warp that is actually in use hashes in full.

    Inactive average pooling is likewise excluded to preserve legacy identities.
    Every setting of an active attention pooling module is included.

    So is an absent auxiliary branch: under ``kind='none'`` its settings are held
    at their defaults and the model is the one every earlier cell trained. An
    active branch hashes in full. Absent uncertainty heads and an unset
    ``split.train_complement`` (U1) are left out for the same reason, and so are
    an absent comparator and the random sampler (O1), the flat sampler's settings under
    any other sampler (PS1), an absent patch branch
    and an unset ``split.group_file`` (N1).
    """
    excluded = HASH_EXCLUDED_PREFIXES
    if cfg.model.pooling.kind == "avg":
        excluded = (*excluded, "model.pooling.")
    if cfg.model.auxiliary.kind == "none":
        excluded = (*excluded, "model.auxiliary.")
    if cfg.model.bins.warp.kind == "none":
        excluded = (*excluded, "model.bins.warp.")
    if cfg.model.uncertainty.kind == "none":
        excluded = (*excluded, "model.uncertainty.")
    if not cfg.split.train_complement:
        excluded = (*excluded, "split.train_complement")
    # O1. An absent comparator and the shuffled loader every earlier cell used.
    if cfg.model.pairwise.kind == "none":
        excluded = (*excluded, "model.pairwise.")
    if cfg.train.sampler.kind == "random":
        excluded = (*excluded, "train.sampler.")
    # PS1. The flat sampler's settings, held at their defaults under every other kind,
    # so O1's neighbour cells keep the identity they were reported under.
    if cfg.train.sampler.kind != "flat":
        excluded = (*excluded, "train.sampler.bin_width", "train.sampler.max_ratio")
    # N1. No tooth tiles, and every image free to fall in any subset.
    if cfg.model.patches.kind == "none":
        excluded = (*excluded, "model.patches.")
    if cfg.split.group_file is None:
        excluded = (*excluded, "split.group_file")
    # F0091. No calibration subset: validation is whole, as in every earlier run.
    if cfg.split.calib_seed is None:
        excluded = (*excluded, "split.calib_seed")
    # N2. No evidence block: the model is the one the cell trained before the field existed.
    if cfg.model.evidence.kind == "none":
        excluded = (*excluded, "model.evidence.")
    # R1. Activation recomputation never changes the model. A fixed patch grid and
    # no layer-wise decay are every cell before the field existed.
    excluded = (*excluded, "model.backbone.grad_checkpointing")
    if not cfg.model.backbone.dynamic_img_size:
        excluded = (*excluded, "model.backbone.dynamic_img_size")
    if cfg.train.optim.layer_decay == 1.0:
        excluded = (*excluded, "train.optim.layer_decay")
    # U2. No ambiguity module: the model and objective are unchanged from earlier cells.
    if cfg.model.ambiguity.kind == "none":
        excluded = (*excluded, "model.ambiguity.")
    # B1. No literature architecture override: legacy cells keep their exact identity hash.
    if cfg.model.literature.kind == "none":
        excluded = (*excluded, "model.literature.")

    flat = flatten(to_dict(cfg))
    kept = {
        k: v
        for k, v in flat.items()
        if not any(k == p or k.startswith(p) for p in excluded)
    }
    return sha256_bytes(canonical_json(kept).encode("utf-8"))


def snapshot(cfg: ExperimentConfig, run_dir: str | Path) -> Path:
    """Write ``config.snapshot.yaml`` -- provably the object the model received."""
    path = Path(run_dir) / "config.snapshot.yaml"
    write_yaml(path, to_dict(cfg))
    return path
