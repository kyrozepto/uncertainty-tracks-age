"""Deterministic data splits, written once and reused by every run.

Protocol A (ch03:213-277) -- stratified 80/10/10 holdout. Two-stage carve with
ceiling rounding: a 20% holdout is taken first, then halved into test and
validation. On the 5,203-image population this yields 4,162 / 520 / 521.

Protocol B (ch03:279-301) -- 5 disjoint stratified folds over the full
population. Each image is held out exactly once, so concatenating the held-out
predictions gives an out-of-fold set at full size.

Both stratify on **sex x age bucket**, with buckets formed from age quantiles.
The age distribution is right-skewed, so without stratification the test subset
can lose its older-adult representation -- the group whose error is largest and
whose behaviour the resolution ablation is specifically checking.

A split is written with a ``.meta.json`` sidecar recording the seed, the
fractions, and the SHA-256 of the metadata file it was derived from. A later
call reuses the file when the sidecar matches and rebuilds when it does not, so
a changed dataset can never be silently paired with a stale split.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..config import ExperimentConfig, SplitConfig
from ..utils import read_json, sha256_file, write_json

__all__ = [
    "SplitError",
    "SplitTable",
    "load_metadata",
    "assign_age_buckets",
    "build_protocol_a",
    "build_protocol_b",
    "build_split",
    "split_path",
    "load_or_build_split",
    "resolve_split",
    "subsample_train",
    "exclude_group_leaks",
    "read_groups",
    "EXCLUDED",
    "CALIBRATION",
    "carve_calibration",
]

SUBSETS = ("train", "val", "test")

# What a row not drawn into a reduced training subset is labelled. Deliberately
# not one of SUBSETS and deliberately not a deleted row: `build_loaders`,
# `predict` and `audit_subsets` all select by subset name, so an excluded image
# disappears from training without disturbing val or test, and it is still
# visible in the table for anyone auditing which images a reduced arm saw.
EXCLUDED = "excluded"
# What a calibration row is labelled (F0091). Like EXCLUDED it is not one of SUBSETS,
# so training and checkpoint selection never read it; only an explicit export does.
CALIBRATION = "calib"
SPLIT_COLUMNS = ("id", "subset", "fold", "sex", "age", "stratum")


class SplitError(RuntimeError):
    """Raised when a split cannot be built or a cached split is unusable."""


@dataclass(frozen=True, slots=True)
class SplitRow:
    id: str
    subset: str
    fold: int
    sex: str
    age: float
    stratum: str


@dataclass(frozen=True, slots=True)
class SplitTable:
    """A materialised split plus the provenance needed to trust it."""

    rows: tuple[SplitRow, ...]
    protocol: str
    seed: int
    metadata_sha256: str

    def ids(self, subset: str) -> list[str]:
        return [r.id for r in self.rows if r.subset == subset]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(SUBSETS, 0)
        for row in self.rows:
            counts[row.subset] = counts.get(row.subset, 0) + 1
        return counts

    def fold_ids(self, fold: int) -> list[str]:
        return [r.id for r in self.rows if r.fold == fold]

    def __len__(self) -> int:
        return len(self.rows)


# --------------------------------------------------------------------------
# Metadata and strata
# --------------------------------------------------------------------------


def load_metadata(path: str | Path) -> list[dict[str, object]]:
    """Read ``metadata.csv`` in file order, which is id order by construction."""
    path = Path(path)
    if not path.is_file():
        raise SplitError(f"metadata file not found: {path}")

    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise SplitError(f"metadata file is empty: {path}")

    missing = {"id", "sex", "age"} - set(rows[0])
    if missing:
        raise SplitError(f"{path}: metadata is missing column(s) {sorted(missing)}")

    records: list[dict[str, object]] = []
    for row in rows:
        records.append({"id": row["id"], "sex": row["sex"], "age": float(row["age"])})

    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise SplitError(f"{path}: metadata contains duplicate ids")
    return records


def assign_age_buckets(ages: Sequence[float], n_buckets: int) -> list[int]:
    """Quantile buckets, computed without numpy so the edges are exactly reproducible.

    Ties are kept in the same bucket, so a heavily repeated age cannot be split
    across strata; bucket sizes are therefore approximately, not exactly, equal.
    """
    if n_buckets < 2:
        raise SplitError("n_buckets must be at least 2")

    order = sorted(range(len(ages)), key=lambda i: (ages[i], i))
    edges: list[float] = []
    for k in range(1, n_buckets):
        position = math.floor(k * len(ages) / n_buckets)
        position = min(position, len(ages) - 1)
        edges.append(ages[order[position]])

    buckets = []
    for age in ages:
        bucket = 0
        for edge in edges:
            if age >= edge:
                bucket += 1
        buckets.append(bucket)
    return buckets


def _strata(records: Sequence[dict[str, object]], n_buckets: int) -> list[str]:
    ages = [float(r["age"]) for r in records]
    buckets = assign_age_buckets(ages, n_buckets)
    return [f"{r['sex']}|{b}" for r, b in zip(records, buckets, strict=True)]


def _grouped(records: Sequence[dict[str, object]], strata: Sequence[str], seed: int) -> dict[str, list[int]]:
    """Indices per stratum, shuffled with a stratum-specific derived seed.

    Deriving the per-stratum seed from ``(seed, stratum)`` rather than consuming
    one shared generator keeps each stratum's shuffle independent of how many
    strata precede it, so adding a bucket does not reshuffle the others.
    """
    import random

    groups: dict[str, list[int]] = {}
    for index, stratum in enumerate(strata):
        groups.setdefault(stratum, []).append(index)

    for stratum, indices in groups.items():
        rng = random.Random(f"{seed}|{stratum}")
        rng.shuffle(indices)
    return dict(sorted(groups.items()))


# --------------------------------------------------------------------------
# Protocol A -- stratified holdout
# --------------------------------------------------------------------------


def build_protocol_a(
    records: Sequence[dict[str, object]],
    cfg: SplitConfig,
    metadata_sha256: str,
) -> SplitTable:
    """Two-stage carve: holdout first, then split the holdout into test and val.

    Sizes follow ch03's derivation, which rounds up at each stage:
    holdout = ceil((val + test) * n), test = ceil(0.5 * holdout), val = the rest.
    """
    # Exact rational arithmetic, not floats: 1556 * 0.1 / 0.2 evaluates to
    # 778.0000000000001 in binary floating point, and a ceiling applied to that
    # silently moves one image between subsets. Split sizes must be a function of
    # the protocol alone, never of evaluation order.
    total = len(records)
    val_frac = Fraction(str(cfg.val_frac))
    test_frac = Fraction(str(cfg.test_frac))
    holdout_frac = val_frac + test_frac

    holdout_total = math.ceil(holdout_frac * total)
    test_total = math.ceil(Fraction(holdout_total) * test_frac / holdout_frac)
    val_total = holdout_total - test_total

    if holdout_total >= total:
        raise SplitError("val_frac + test_frac leaves no training data")

    strata = _strata(records, cfg.age_buckets)
    groups = _grouped(records, strata, cfg.seed)

    # Largest-remainder apportionment: give each stratum its exact quota, then
    # hand the leftover places to the strata with the largest fractional part.
    # This keeps the global totals exact while holding the strata proportional.
    test_quota = _apportion({s: len(i) for s, i in groups.items()}, test_total, total)
    val_quota = _apportion({s: len(i) for s, i in groups.items()}, val_total, total)

    subsets: dict[int, str] = {}
    for stratum, indices in groups.items():
        n_test = min(test_quota[stratum], len(indices))
        n_val = min(val_quota[stratum], len(indices) - n_test)
        for position, index in enumerate(indices):
            if position < n_test:
                subsets[index] = "test"
            elif position < n_test + n_val:
                subsets[index] = "val"
            else:
                subsets[index] = "train"

    rows = tuple(
        SplitRow(
            id=str(record["id"]),
            subset=subsets[index],
            fold=-1,
            sex=str(record["sex"]),
            age=float(record["age"]),
            stratum=strata[index],
        )
        for index, record in enumerate(records)
    )

    table = SplitTable(rows=rows, protocol="A", seed=cfg.seed, metadata_sha256=metadata_sha256)
    counts = table.counts()
    if counts["test"] != test_total or counts["val"] != val_total:
        raise SplitError(
            f"apportionment produced {counts} but the protocol requires "
            f"test={test_total}, val={val_total}"
        )
    return table


def _apportion(sizes: dict[str, int], quota: int, total: int) -> dict[str, int]:
    """Largest-remainder apportionment of ``quota`` places across strata."""
    exact = {s: n * quota / total for s, n in sizes.items()}
    assigned = {s: int(math.floor(v)) for s, v in exact.items()}
    remaining = quota - sum(assigned.values())

    # Ties broken by stratum name so the result never depends on dict ordering.
    ranked = sorted(exact, key=lambda s: (-(exact[s] - assigned[s]), s))
    for stratum in ranked[:remaining]:
        assigned[stratum] += 1
    return assigned


# --------------------------------------------------------------------------
# Protocol B -- stratified k-fold
# --------------------------------------------------------------------------


def build_protocol_b(
    records: Sequence[dict[str, object]],
    cfg: SplitConfig,
    metadata_sha256: str,
) -> SplitTable:
    """Assign every image to exactly one fold.

    Fold assignment depends only on the metadata, the seed, the bucket count and
    the fold count -- never on which model is being trained. Two models compared
    under Protocol B therefore see identical folds, which is the precondition for
    the paired bootstrap and the Wilcoxon test.
    """
    strata = _strata(records, cfg.age_buckets)
    groups = _grouped(records, strata, cfg.seed)

    folds: dict[int, int] = {}
    for offset, (_, indices) in enumerate(groups.items()):
        # Deal round-robin within each stratum, starting at a stratum-dependent
        # offset so that small strata do not all pile into fold 0.
        for position, index in enumerate(indices):
            folds[index] = (position + offset) % cfg.n_folds

    rows = tuple(
        SplitRow(
            id=str(record["id"]),
            subset="",  # filled per-run by select_fold
            fold=folds[index],
            sex=str(record["sex"]),
            age=float(record["age"]),
            stratum=strata[index],
        )
        for index, record in enumerate(records)
    )
    return SplitTable(rows=rows, protocol="B", seed=cfg.seed, metadata_sha256=metadata_sha256)


def select_fold(table: SplitTable, fold: int, *, val_frac: float = 0.10, seed: int = 42) -> SplitTable:
    """Materialise one Protocol B round as train / val / test subsets.

    The held-out fold becomes ``test``; a deterministic slice of the remaining
    folds becomes ``val`` so that checkpoint selection still has data it never
    trained on, exactly as under Protocol A.
    """
    import random

    if table.protocol != "B":
        raise SplitError("select_fold applies to protocol B tables only")

    remainder = [i for i, row in enumerate(table.rows) if row.fold != fold]
    rng = random.Random(f"{seed}|fold{fold}|val")
    shuffled = list(remainder)
    rng.shuffle(shuffled)
    n_val = math.ceil(val_frac * len(shuffled))
    val_indices = set(shuffled[:n_val])

    rows = []
    for index, row in enumerate(table.rows):
        if row.fold == fold:
            subset = "test"
        elif index in val_indices:
            subset = "val"
        else:
            subset = "train"
        rows.append(
            SplitRow(row.id, subset, row.fold, row.sex, row.age, row.stratum)
        )
    return SplitTable(tuple(rows), "B", table.seed, table.metadata_sha256)


# --------------------------------------------------------------------------
# Training-set size (A8)
# --------------------------------------------------------------------------


def _draw_order(seed: int, stratum: str, image_id: str) -> str:
    """A row's position in its stratum's draw, from the seed and the id alone.

    Not `random.shuffle`: the order has to be a pure function of the row, never
    of how many rows preceded it. That is what makes the 25% subset a subset of
    the 50% one and makes both identical across the three model arms, which is
    the whole basis on which a reduced-data arm is read against the full one.
    """
    import hashlib

    return hashlib.sha256(f"{seed}|{stratum}|{image_id}".encode()).hexdigest()


def subsample_train(
    table: SplitTable, fraction: float, *, seed: int, complement: bool = False
) -> SplitTable:
    """Keep ``fraction`` of the training subset, stratified and nested.

    Only ``train`` rows are touched. ``val`` and ``test`` keep every row, so a
    reduced arm selects checkpoints on the same validation set and is evaluated
    on the same held-out images as the full-data arm -- the paired comparison
    would be meaningless otherwise.

    Nesting is structural rather than asserted. Each row gets a position score
    ``(rank + 0.5) / stratum_size`` from its rank within its own stratum, the
    training rows are sorted by that score, and the subset is a **prefix** of
    that one ordering. A prefix of a fixed sequence is nested in every longer
    prefix by construction, and because the score is a within-stratum quantile,
    a prefix of length m holds about ``m * n_stratum / n_train`` rows of each
    stratum -- proportional allocation, without the largest-remainder method's
    exposure to the Alabama paradox, where a stratum can *lose* a place as the
    total grows and break the nesting.

    ``complement=True`` keeps the training rows the prefix leaves out instead
    (U1): at ``fraction = 0.5`` the two calls partition the training subset into
    two halves, one per cross-fitting teacher.
    """
    if not 0.0 < fraction <= 1.0:
        raise SplitError(f"train_fraction must lie in (0, 1], got {fraction}")
    if fraction == 1.0:
        if complement:
            raise SplitError("the complement of the whole training subset is empty")
        return table

    train_indices = [i for i, row in enumerate(table.rows) if row.subset == "train"]
    if not train_indices:
        raise SplitError("split has no training rows to subsample")

    by_stratum: dict[str, list[int]] = {}
    for index in train_indices:
        by_stratum.setdefault(table.rows[index].stratum, []).append(index)

    scored: list[tuple[float, str, str, int]] = []
    for stratum, indices in sorted(by_stratum.items()):
        ordered = sorted(indices, key=lambda i: _draw_order(seed, stratum, table.rows[i].id))
        size = len(ordered)
        for rank, index in enumerate(ordered):
            scored.append(((rank + 0.5) / size, stratum, table.rows[index].id, index))
    scored.sort(key=lambda item: item[:3])

    keep_total = math.ceil(fraction * len(train_indices))
    keep = {item[3] for item in scored[:keep_total]}
    if complement:
        keep = set(train_indices) - keep
        keep_total = len(train_indices) - keep_total

    rows = tuple(
        row
        if row.subset != "train" or index in keep
        else SplitRow(row.id, EXCLUDED, row.fold, row.sex, row.age, row.stratum)
        for index, row in enumerate(table.rows)
    )
    reduced = SplitTable(rows, table.protocol, table.seed, table.metadata_sha256)

    kept = sum(1 for row in reduced.rows if row.subset == "train")
    if kept != keep_total:
        raise SplitError(f"subsample kept {kept} training rows but asked for {keep_total}")
    return reduced


# --------------------------------------------------------------------------
# Repeat radiographs (N1)
# --------------------------------------------------------------------------


def read_groups(path: str | Path) -> dict[str, int]:
    """``{id: group}`` from an ``id,group`` table; relative paths start at the repository."""
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    if not path.is_file():
        raise SplitError(f"group table not found: {path}")
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["id"]: int(row["group"]) for row in csv.DictReader(handle)}


def carve_calibration(table: SplitTable, seed: int) -> SplitTable:
    """Move half of ``val`` into :data:`CALIBRATION`, out of reach of training and selection (F0091).

    The rows are ranked by SHA-256 of ``"{seed}:{id}"``. The first ``n // 2`` stay ``val`` and
    serve checkpoint selection and scale fitting, and the rest become calibration rows. With
    ``seed = 20261206`` this is the tune/calibration halving the TMI analyses applied after
    training (``tune_mask`` in experiments/dental_seeds/02), so the halves hold the same images as before.
    """
    val = [row.id for row in table.rows if row.subset == "val"]
    order = sorted(val, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    calib = set(order[len(val) // 2:])
    rows = tuple(
        SplitRow(row.id, CALIBRATION, row.fold, row.sex, row.age, row.stratum) if row.id in calib else row
        for row in table.rows
    )
    return SplitTable(rows, table.protocol, table.seed, table.metadata_sha256)


def exclude_group_leaks(table: SplitTable, groups: dict[str, int]) -> SplitTable:
    """Keep each person's images in one subset of this run, the most held-out one.

    Test outranks calibration, calibration outranks validation, and validation
    outranks training. A copy in a lower
    subset is marked :data:`EXCLUDED`, so no test image is lost and the fold file on
    disk, with its digest, does not change.
    """
    missing = [row.id for row in table.rows if row.id not in groups]
    if missing:
        raise SplitError(f"{len(missing)} split rows have no group, e.g. {missing[:3]}")
    rank = {"test": 0, CALIBRATION: 1, "val": 2, "train": 3}
    best: dict[int, int] = {}
    for row in table.rows:
        if row.subset in rank:
            group = groups[row.id]
            best[group] = min(best.get(group, 9), rank[row.subset])
    rows = tuple(
        SplitRow(row.id, EXCLUDED, row.fold, row.sex, row.age, row.stratum)
        if row.subset in rank and rank[row.subset] > best[groups[row.id]]
        else row
        for row in table.rows
    )
    return SplitTable(rows, table.protocol, table.seed, table.metadata_sha256)


# --------------------------------------------------------------------------
# Build, persist, reuse
# --------------------------------------------------------------------------


def build_split(metadata_csv: str | Path, cfg: SplitConfig) -> SplitTable:
    records = load_metadata(metadata_csv)
    digest = sha256_file(metadata_csv)
    if cfg.protocol == "A":
        return build_protocol_a(records, cfg, digest)
    return build_protocol_b(records, cfg, digest)


def split_path(splits_dir: str | Path, cfg: SplitConfig) -> Path:
    """Stable filename encoding everything the split depends on."""
    if cfg.protocol == "A":
        stem = f"protocolA_seed{cfg.seed}_val{cfg.val_frac:g}_test{cfg.test_frac:g}_q{cfg.age_buckets}"
    else:
        stem = f"protocolB_seed{cfg.seed}_k{cfg.n_folds}_q{cfg.age_buckets}"
    return Path(splits_dir) / f"{stem}.csv"


def write_split(path: str | Path, table: SplitTable, cfg: SplitConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(SPLIT_COLUMNS)
        for row in table.rows:
            writer.writerow([row.id, row.subset, row.fold, row.sex, f"{row.age:.2f}", row.stratum])

    write_json(
        path.with_suffix(".csv.meta.json"),
        {
            "protocol": table.protocol,
            "seed": table.seed,
            "val_frac": cfg.val_frac,
            "test_frac": cfg.test_frac,
            "age_buckets": cfg.age_buckets,
            "n_folds": cfg.n_folds,
            "n_rows": len(table),
            "counts": table.counts(),
            "metadata_sha256": table.metadata_sha256,
            "split_sha256": sha256_file(path),
        },
    )
    return path


def read_split(path: str | Path) -> SplitTable:
    path = Path(path)
    sidecar = read_json(path.with_suffix(".csv.meta.json"))

    with open(path, encoding="utf-8", newline="") as handle:
        rows = tuple(
            SplitRow(
                id=r["id"],
                subset=r["subset"],
                fold=int(r["fold"]),
                sex=r["sex"],
                age=float(r["age"]),
                stratum=r["stratum"],
            )
            for r in csv.DictReader(handle)
        )
    return SplitTable(
        rows=rows,
        protocol=sidecar["protocol"],
        seed=int(sidecar["seed"]),
        metadata_sha256=sidecar["metadata_sha256"],
    )


def load_or_build_split(
    metadata_csv: str | Path,
    splits_dir: str | Path,
    cfg: SplitConfig,
    *,
    force: bool = False,
) -> tuple[SplitTable, Path]:
    """Reuse the split on disk when it still matches, otherwise rebuild it.

    The sidecar's ``metadata_sha256`` is the guard. A cache rebuild changes that
    digest, which invalidates the split rather than silently pairing new images
    with old assignments.
    """
    path = split_path(splits_dir, cfg)
    digest = sha256_file(metadata_csv)

    if path.is_file() and not force:
        sidecar_path = path.with_suffix(".csv.meta.json")
        if sidecar_path.is_file():
            sidecar = read_json(sidecar_path)
            if sidecar.get("metadata_sha256") == digest:
                return read_split(path), path

    table = build_split(metadata_csv, cfg)
    write_split(path, table, cfg)
    return table, path


def resolve_split(cfg: ExperimentConfig) -> tuple[SplitTable, Path]:
    """The split one experiment sees: loaded or built, and folded under protocol B.

    Takes the whole :class:`~panocnn.config.ExperimentConfig` because the answer
    depends on both the split parameters and the paths. It lives here rather than
    in :mod:`panocnn.train.run` so that a caller who only wants to know which
    images a run held out -- the reporting audit, which loads no model -- does not
    import torch to find out. ``prepare_split`` is this function.
    """
    table, path = load_or_build_split(cfg.paths.metadata_csv, cfg.paths.splits_dir, cfg.split)
    if cfg.split.protocol == "B":
        if cfg.split.fold is None:
            raise SplitError("protocol B requires split.fold to name the held-out fold")
        table = select_fold(table, cfg.split.fold, seed=cfg.split.seed)

    # Calibration is carved before the group rule, so the halves are fixed by the
    # validation images alone and a person's copies then go to the most held-out subset.
    if cfg.split.calib_seed is not None:
        table = carve_calibration(table, cfg.split.calib_seed)

    if cfg.split.group_file:
        table = exclude_group_leaks(table, read_groups(cfg.split.group_file))

    # After the protocol has carved its subsets, never before: A8 varies how much
    # of the training subset is used, not how the population is partitioned. The
    # split file on disk -- and therefore `split_sha256`, which `verify_fold_match`
    # pairs models on -- is the full one, unchanged.
    if cfg.split.train_fraction < 1.0:
        table = subsample_train(
            table, cfg.split.train_fraction, seed=cfg.split.seed,
            complement=cfg.split.train_complement,
        )
    return table, path
