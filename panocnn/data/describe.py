"""Dataset statistics, recomputed rather than remembered.

ch03:112-147 states the population figures the thesis rests on -- 5,203 images,
65.02% female, mean age 30.74, median 25.09, sd 17.48, range 4.08 to 88.16 -- and
ch03:147 defers the *visualisations* of those distributions to chapter four
explicitly. The cache manifest records only the count, the sex split, and the age
range, so four of those numbers had no producer in this codebase and would have
had to be transcribed from an earlier notebook.

This module recomputes all of them from ``metadata.csv``, and adds the two things
chapter four needs beyond the summary line:

* **Composition per subset and per fold.** ch03:214 claims the split is stratified
  on sex x age quintile. That claim is checkable: if it holds, train, validation
  and test carry the same sex ratio and the same age profile. Printing the
  composition is what lets the chapter show the stratification worked rather than
  assert that it was requested.
* **The age x sex crosstab**, which is the table behind the by-sex age figure.

Nothing here reads an image, so it runs anywhere in under a second.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import SplitConfig
from ..utils import sha256_file

__all__ = ["describe_ages", "describe_dataset", "describe_splits"]

# Decades, matching the evaluation groups so the data description and the error
# tables in chapter four are cut the same way.
AGE_EDGES: tuple[float, ...] = (20.0, 30.0, 40.0, 50.0, 60.0)


def _quantile(ordered: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics; the numpy default method."""
    if not ordered:
        return math.nan
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[int(position)]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def describe_ages(ages: Sequence[float]) -> dict[str, Any]:
    """Count, mean, sample standard deviation, and the five-number summary."""
    n = len(ages)
    if n == 0:
        return {"n": 0}

    ordered = sorted(ages)
    mean = sum(ordered) / n
    # Sample standard deviation (n - 1), which is what a descriptive table of a
    # study population reports.
    variance = sum((a - mean) ** 2 for a in ordered) / (n - 1) if n > 1 else 0.0

    return {
        "n": n,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": ordered[0],
        "q1": _quantile(ordered, 0.25),
        "median": _quantile(ordered, 0.50),
        "q3": _quantile(ordered, 0.75),
        "max": ordered[-1],
    }


def _decade_counts(ages: Sequence[float]) -> dict[str, int]:
    labels = [f"<{AGE_EDGES[0]:g}"]
    labels += [f"{lo:g}-{hi:g}" for lo, hi in zip(AGE_EDGES, AGE_EDGES[1:], strict=False)]
    labels.append(f"{AGE_EDGES[-1]:g}+")

    counts = dict.fromkeys(labels, 0)
    for age in ages:
        index = sum(1 for edge in AGE_EDGES if age >= edge)
        counts[labels[index]] += 1
    return counts


def describe_dataset(metadata_csv: str | Path) -> dict[str, Any]:
    """Population statistics for the whole preprocessed dataset."""
    from .splits import load_metadata

    path = Path(metadata_csv)
    records = load_metadata(path)
    ages = [float(r["age"]) for r in records]
    sexes = [str(r["sex"]) for r in records]

    by_sex: dict[str, list[float]] = {}
    for sex, age in zip(sexes, ages, strict=True):
        by_sex.setdefault(sex, []).append(age)

    total = len(records)
    return {
        "metadata_csv": str(path),
        "metadata_sha256": sha256_file(path),
        "n_images": total,
        "sex_counts": {sex: len(values) for sex, values in sorted(by_sex.items())},
        "sex_fractions": {sex: len(values) / total for sex, values in sorted(by_sex.items())},
        "age": describe_ages(ages),
        "age_by_sex": {sex: describe_ages(values) for sex, values in sorted(by_sex.items())},
        "decade_counts": _decade_counts(ages),
        "decade_counts_by_sex": {
            sex: _decade_counts(values) for sex, values in sorted(by_sex.items())
        },
    }


def describe_splits(metadata_csv: str | Path, splits_dir: str | Path, cfg: SplitConfig) -> dict[str, Any]:
    """Composition of each subset (Protocol A) or fold (Protocol B).

    The point is comparability, not size: a stratified split should leave every
    part carrying the same sex ratio and the same age profile as the whole. Where
    it does not, the difference belongs in the chapter rather than in a footnote.
    """
    from .splits import load_or_build_split

    table, path = load_or_build_split(metadata_csv, splits_dir, cfg)

    if table.protocol == "A":
        parts = {
            subset: [r for r in table.rows if r.subset == subset]
            for subset in ("train", "val", "test")
        }
    else:
        folds = sorted({r.fold for r in table.rows})
        parts = {f"fold{f}": [r for r in table.rows if r.fold == f] for f in folds}

    described = {}
    for name, rows in parts.items():
        ages = [r.age for r in rows]
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.sex] = counts.get(row.sex, 0) + 1
        described[name] = {
            "n": len(rows),
            "sex_counts": dict(sorted(counts.items())),
            "sex_fractions": {
                sex: count / len(rows) for sex, count in sorted(counts.items())
            }
            if rows
            else {},
            "age": describe_ages(ages),
            "decade_counts": _decade_counts(ages),
        }

    return {
        "split_file": str(path),
        "protocol": table.protocol,
        "seed": table.seed,
        "metadata_sha256": table.metadata_sha256,
        "n_strata": len({r.stratum for r in table.rows}),
        "parts": described,
    }
