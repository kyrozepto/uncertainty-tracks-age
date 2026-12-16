"""Find training runs that earlier Kaggle sessions left among the mounted inputs.

``/kaggle/working`` does not survive a session. Attaching a finished kernel's output mounts its
``runs/`` directory read-only under ``/kaggle/input``, and the training scripts in ``experiments/``
use these functions to locate the runs they reuse or resume.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path


def mounted_runs_roots(base: Path = Path("/kaggle/input")) -> list[Path]:
    """Every mounted `runs/` directory, at the depths Kaggle mounts inputs at.

    Bounded rather than recursive: `**` over an attached image dataset walks
    thousands of files to find nothing.
    """
    if not base.is_dir():
        return []
    found: list[Path] = []
    for pattern in ("runs", "*/runs", "*/*/runs", "*/*/*/runs"):
        found += [p for p in base.glob(pattern) if p.is_dir()]
    return sorted(set(found))


def epochs_run(run_dir: Path) -> int:
    """Rows in `history.csv`, i.e. how far this copy of the run got."""
    history = run_dir / "history.csv"
    if not history.is_file():
        return 0
    with history.open(encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def discover(roots: Iterable[Path] | None = None) -> dict[str, Path]:
    """Map cell id -> the furthest-progressed copy of that run among the inputs.

    Sessions overlap: a cell that ran out of time in session 3 and continued in
    session 4 appears in both outputs. The copy with more epochs is the one to
    resume from.
    """
    best: dict[str, Path] = {}
    for root in roots if roots is not None else mounted_runs_roots():
        for candidate in sorted(p for p in root.iterdir() if p.is_dir()):
            current = best.get(candidate.name)
            if current is None or epochs_run(candidate) > epochs_run(current):
                best[candidate.name] = candidate
    return best
