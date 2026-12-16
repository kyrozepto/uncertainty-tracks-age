"""Execution environment: where the data is mounted and where output goes.

This module exists once. In the previous codebase the Kaggle dataset probe was
copy-pasted into 49 files, so a fix to it required editing every launcher.

Library defaults stay portable (see :class:`~panocnn.config.PathsConfig`);
Kaggle paths are injected here, at launch, as config overrides.

Hardware topology is deliberately **not** here. It used to be, as a table of
named runtime presets that nothing ever read, while the effective batch of 64
was being asserted from ``train.num_processes`` in the configuration. Two places
to say "two GPUs" is one place to disagree, and the configuration is the one the
protocol checks, the manifest records, and isolation locks. See
:mod:`panocnn.train.launch`.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "detect_env",
    "resolve_kaggle_dataset",
    "kaggle_overrides",
]

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def detect_env() -> str:
    """``"kaggle"``, ``"colab"``, or ``"local"``."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or KAGGLE_INPUT.is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def resolve_kaggle_dataset(slug: str, *, owner: str | None = None) -> Path:
    """Find a mounted Kaggle dataset by slug.

    Kaggle mounts inputs under several shapes depending on how the dataset was
    attached, so probe the known layouts in order and fall back to a glob.
    """
    candidates = [KAGGLE_INPUT / slug]
    if owner:
        candidates += [KAGGLE_INPUT / owner / slug, KAGGLE_INPUT / "datasets" / owner / slug]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    for match in sorted(KAGGLE_INPUT.glob(f"**/{slug}")):
        if match.is_dir():
            return match

    mounted = sorted(p.name for p in KAGGLE_INPUT.iterdir()) if KAGGLE_INPUT.is_dir() else []
    raise FileNotFoundError(
        f"Kaggle dataset {slug!r} is not mounted. Attached inputs: {mounted or '<none>'}"
    )


def kaggle_overrides(
    cache_root: Path,
    *,
    run_dir: Path | None = None,
    metadata_name: str = "metadata.csv",
) -> list[str]:
    """Dotted config overrides that point a run at Kaggle storage.

    Returned as override strings rather than mutated defaults so that the
    resolved config -- and therefore the run snapshot -- records exactly which
    paths were used.

    The cache *root* is injected, not a resolution directory. Each cell derives
    its own ``paths.cache_dir`` from the root and its input resolution
    (:class:`~panocnn.config.PathsConfig`), so pointing a whole sweep at Kaggle
    storage cannot flatten a resolution ablation onto one resolution.
    """
    run_dir = run_dir or (KAGGLE_WORKING / "runs")
    return [
        f"paths.cache_root={cache_root.as_posix()}",
        f"paths.metadata_csv={(cache_root / metadata_name).as_posix()}",
        f"paths.splits_dir={(KAGGLE_WORKING / 'splits').as_posix()}",
        f"paths.runs_dir={run_dir.as_posix()}",
        f"paths.report_dir={(KAGGLE_WORKING / 'reports').as_posix()}",
    ]
