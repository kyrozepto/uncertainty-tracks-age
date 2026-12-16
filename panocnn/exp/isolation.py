"""Factor isolation: proving that an ablation cell varies exactly one thing.

ch03:1367 states the contract -- a cell qualifies only if it differs from the
reference configuration in exactly one factor, with seed, source images, split
file, backbone, epoch budget, schedule, and lambda_sigma all held fixed. A cell
forced to change a second factor is reported openly as confounded, with the
co-varying factors named, and is excluded from directional conclusions.

In the previous codebase that contract lived in prose. Here it is a computation:
flatten both resolved configs, diff them, and classify every difference. The
check runs *before* a cell trains, so a broken sweep fails in seconds rather
than after a GPU hour, and again at report time from the persisted snapshots.

The provenance check is what makes the resolution ablation honest. Changing
resolution means reading different files, so "same images" cannot be assumed --
it is verified against the digests recorded in the cache manifest and the run
manifest.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config import ExperimentConfig, flatten, to_dict
from ..utils import read_json

__all__ = [
    "FACTOR_MAP",
    "LOCKED_KEYS",
    "IGNORED_KEYS",
    "IsolationReport",
    "classify_key",
    "diff_configs",
    "verify_isolation",
    "check_provenance",
]

# Dotted key (glob) -> the experimental factor it belongs to. A cell may vary the
# keys of exactly one factor. Resolution owns three keys because changing the
# input size necessarily changes which cache directory is read.
FACTOR_MAP: dict[str, str] = {
    "model.bins.*": "bins",
    # Inside `model.bins.*` and deliberately its own factor: reparametrising the
    # age axis is not the same treatment as changing how many bins cover it, and
    # a cell that did both would otherwise report as isolated.
    "model.bins.warp.*": "warp",
    "model.sigma.value": "sigma_fixed",
    "model.sigma.max": "sigma_max",
    "model.sigma.mode": "sigma_mode",
    "data.image_height": "resolution",
    "data.image_width": "resolution",
    "paths.cache_dir": "resolution",
    "augment.*": "augmentation",
    "model.backbone.*": "backbone",
    # A8. Mapped rather than locked: `split.train_fraction` is the one split key
    # that names a factor instead of the partition. The keys that define the
    # partition -- protocol, seed, fold count, val/test fractions -- stay locked
    # beside it, so an arm may shrink the training subset and may not redraw it.
    "split.train_fraction": "train_fraction",
    # U1. Which half of a reduced training subset is kept is part of the same
    # factor as how much of it is kept.
    "split.train_complement": "train_fraction",
    # G1. The training-only pixel-level branch and the objective it is trained
    # with are one treatment: the branch exists for its loss alone.
    "model.auxiliary.*": "auxiliary",
    # U1. The error-coupled uncertainty heads and their loss, likewise.
    "model.uncertainty.*": "uncertainty",
    # O1. The comparator and its loss are one treatment; how batches are cut is
    # another, so a cell that changed both reports as confounded.
    "model.pairwise.*": "pairwise",
    "train.sampler.*": "sampler",
    # U2. Per-case forensic ambiguity heads and proper objectives.
    "model.ambiguity.*": "ambiguity",
}

# Differences here are never a legitimate factor: they break comparability
# outright, whatever else the cell was trying to test.
LOCKED_KEYS: frozenset[str] = frozenset(
    {
        "seed",
        "split.protocol",
        "split.seed",
        "split.val_frac",
        "split.test_frac",
        "split.age_buckets",
        "split.n_folds",
        "model.head.*",
        "model.sigma.min",
        "model.sigma.init",
        "loss.lambda_kl",
        "loss.lambda_sigma",
        "loss.sigma_prior",
        "train.epochs",
        "train.batch_size",
        "train.grad_accumulation",
        "train.num_processes",
        "train.precision",
        "train.early_stopping_patience",
        "train.selection_metric",
        "train.selection_mode",
        "train.optim.*",
        "eval.*",
    }
)

# Bookkeeping, not method. These differ between any two cells by construction.
IGNORED_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "reference_config",
        "declared_factor",
        "logging.*",
        "paths.runs_dir",
        "paths.report_dir",
        "paths.splits_dir",
        # Loader throughput, not method: these change how fast samples arrive,
        # not which ones or in what order. Excluded from the config hash for the
        # same reason.
        "data.num_workers",
        "data.pin_memory",
        "split.fold",
        "train.limit_batches",
    }
)


@dataclass(frozen=True, slots=True)
class IsolationReport:
    """The verdict for one cell against its reference."""

    cell_id: str
    reference_id: str
    status: Literal["isolated", "confounded"]
    declared_factor: str | None
    changed_factors: frozenset[str]
    violations: tuple[str, ...] = ()
    diff: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def is_isolated(self) -> bool:
        return self.status == "isolated"

    def explain(self) -> str:
        if self.is_isolated:
            factors = ", ".join(sorted(self.changed_factors)) or "none"
            return f"{self.cell_id}: isolated (varies {factors})"
        reasons = "; ".join(self.violations) or "unclassified difference"
        return f"{self.cell_id}: CONFOUNDED -- {reasons}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "reference_id": self.reference_id,
            "status": self.status,
            "declared_factor": self.declared_factor,
            "changed_factors": sorted(self.changed_factors),
            "violations": list(self.violations),
            "diff": {k: list(v) for k, v in sorted(self.diff.items())},
        }


def _matches(key: str, patterns: frozenset[str] | dict[str, str]) -> bool:
    return any(key == p or fnmatch.fnmatch(key, p) for p in patterns)


def classify_key(key: str) -> str | None:
    """Return the factor a dotted key belongs to, or None if unmapped.

    The most specific matching pattern wins, measured by pattern length. Two
    patterns overlap on purpose -- ``model.bins.warp.*`` sits inside
    ``model.bins.*`` -- and a warp arm must not be reported as a bin-count arm.
    Ordering the map by hand would work today and break the first time someone
    reformats it, so specificity is computed rather than assumed.
    """
    matches = [
        (pattern, factor)
        for pattern, factor in FACTOR_MAP.items()
        if key == pattern or fnmatch.fnmatch(key, pattern)
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: len(item[0]))[1]


def diff_configs(
    cell: ExperimentConfig, reference: ExperimentConfig
) -> dict[str, tuple[Any, Any]]:
    """Dotted leaf differences, excluding pure bookkeeping."""
    cell_flat = flatten(to_dict(cell))
    reference_flat = flatten(to_dict(reference))

    differences: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(cell_flat) | set(reference_flat)):
        if _matches(key, IGNORED_KEYS):
            continue
        before, after = reference_flat.get(key), cell_flat.get(key)
        if before != after:
            differences[key] = (before, after)
    return differences


def verify_isolation(
    cell: ExperimentConfig,
    reference: ExperimentConfig,
    *,
    declared_factor: str | None = None,
) -> IsolationReport:
    """Check that ``cell`` varies exactly the factor it claims to vary."""
    declared = declared_factor if declared_factor is not None else cell.declared_factor
    differences = diff_configs(cell, reference)

    # The reference arm of a group is the reference. It varies nothing, and
    # comparing it with itself is trivially isolated.
    if not differences:
        return IsolationReport(
            cell_id=cell.id,
            reference_id=reference.id,
            status="isolated",
            declared_factor=declared,
            changed_factors=frozenset(),
        )

    violations: list[str] = []
    changed: set[str] = set()

    for key in differences:
        if _matches(key, LOCKED_KEYS):
            violations.append(f"locked_violation:{key}")
            continue
        factor = classify_key(key)
        if factor is None:
            # Not wrong in itself, but it must be classified deliberately:
            # silently absorbing an unknown key is how a second factor sneaks in.
            violations.append(f"unclassified_key:{key}")
            continue
        changed.add(factor)

    if declared is None:
        # Undeclared cells may still vary at most one factor.
        if len(changed) > 1:
            violations += [f"undeclared_factor:{f}" for f in sorted(changed)]
    else:
        if declared not in changed:
            violations.append(f"declared_factor_unchanged:{declared}")
        violations += [f"undeclared_factor:{f}" for f in sorted(changed - {declared})]

    return IsolationReport(
        cell_id=cell.id,
        reference_id=reference.id,
        status="isolated" if not violations else "confounded",
        declared_factor=declared,
        changed_factors=frozenset(changed),
        violations=tuple(violations),
        diff=differences,
    )


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

# Digests that must agree between two cells for their data to be comparable.
# `protocol_sha256` deliberately excludes the target size, so the resolution
# ablation can differ in output size and in nothing else.
PROVENANCE_KEYS = ("source_listing_sha256", "protocol_sha256", "metadata_sha256")


def check_provenance(
    cell_cache: str | Path, reference_cache: str | Path
) -> list[str]:
    """Compare two cache manifests. Returns a list of violations, empty if equal.

    This is what makes the resolution ablation's isolation claim verifiable: the
    three arms are built in one pass over one sorted source listing and share a
    single ``metadata.csv``, so all three digests must match exactly. If a
    resolution is ever regenerated on its own, this reports it rather than
    letting a preprocessing difference be read as a resolution effect.
    """
    cell = _load_cache_manifest(cell_cache)
    reference = _load_cache_manifest(reference_cache)

    if cell is None or reference is None:
        missing = cell_cache if cell is None else reference_cache
        return [f"provenance_unverifiable:missing cache_manifest.json near {missing}"]

    return [
        f"provenance_mismatch:{key}"
        for key in PROVENANCE_KEYS
        if cell.get(key) != reference.get(key)
    ]


def _load_cache_manifest(cache_dir: str | Path) -> dict[str, Any] | None:
    """The manifest sits beside the resolution directories, not inside them."""
    directory = Path(cache_dir)
    for candidate in (directory / "cache_manifest.json", directory.parent / "cache_manifest.json"):
        if candidate.is_file():
            return read_json(candidate)
    return None


def verify_cell(
    cell: ExperimentConfig,
    reference: ExperimentConfig,
    *,
    declared_factor: str | None = None,
    check_data: bool = True,
) -> IsolationReport:
    """Full check: config isolation plus data provenance."""
    report = verify_isolation(cell, reference, declared_factor=declared_factor)
    if not check_data:
        return report

    violations = list(report.violations)
    violations += check_provenance(cell.paths.cache_dir, reference.paths.cache_dir)

    return IsolationReport(
        cell_id=report.cell_id,
        reference_id=report.reference_id,
        status="isolated" if not violations else "confounded",
        declared_factor=report.declared_factor,
        changed_factors=report.changed_factors,
        violations=tuple(violations),
        diff=report.diff,
    )
