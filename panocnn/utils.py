"""Small shared primitives: seeding, hashing, a generic registry, and file IO.

Everything here is dependency-light on purpose -- ``config`` imports from this
module, so it must not import torch at module scope.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Generic, TypeVar

import yaml

__all__ = [
    "Registry",
    "seed_everything",
    "sha256_bytes",
    "sha256_file",
    "sha256_obj",
    "sha256_listing",
    "read_yaml",
    "write_yaml",
    "read_json",
    "write_json",
    "canonical_json",
]


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

T = TypeVar("T")


class Registry(Generic[T]):
    """Name -> factory mapping.

    The point of this class is that adding a new head, loss, or metric is a
    decorator plus a YAML file, with no edit to any core module. Factories
    always take a typed config object, never loose kwargs.
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(factory: T) -> T:
            if name in self._entries:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._entries[name] = factory
            return factory

        return decorator

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError:
            known = ", ".join(sorted(self._entries)) or "<none>"
            raise KeyError(f"unknown {self.kind} {name!r}; registered: {known}") from None

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._entries))

    def __len__(self) -> int:
        return len(self._entries)


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed python, numpy, and torch. torch is imported lazily."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dep in practice
        pass

    try:
        import torch
    except ImportError:  # pragma: no cover
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------

_CHUNK = 1024 * 1024


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    """Stable JSON: sorted keys, no incidental whitespace, tuples become lists.

    Two configs that differ only in key order must hash identically, so this is
    the single serialisation used for every content hash in the project.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__} to JSON")


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_listing(paths: Iterable[Path], *, root: Path | None = None) -> str:
    """Hash a set of files by (relative posix name, size), not by content.

    Used to detect "the image set changed" cheaply across 5k files. Paths are
    normalised to forward slashes and sorted so the digest is identical on
    Windows and Linux.
    """
    rows = []
    for path in sorted(paths):
        name = path.relative_to(root).as_posix() if root else path.name
        rows.append((name, path.stat().st_size))
    rows.sort()
    return sha256_obj(rows)


# --------------------------------------------------------------------------
# File IO
# --------------------------------------------------------------------------


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping at the top level, got {type(data).__name__}")
    return data


def write_yaml(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True, default_flow_style=False)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any, *, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=indent, sort_keys=True, default=_json_default)
        handle.write("\n")
