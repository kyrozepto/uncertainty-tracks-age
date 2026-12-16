"""Out-of-fold aggregation for Protocol B.

ch03:279-301 defines Protocol B as five disjoint folds over the full population,
every image held out exactly once, so that concatenating the held-out predictions
yields one evaluation set at full size (n = 5202). ch03:1651-1658 then reports
that set as a robustness check beside Protocol A.

``configs/sweeps/protocol_b_oof.yaml`` has always declared the aggregation --
``aggregate: {kind: oof_concat, group_by: _model, expect_n: 5202}`` -- but nothing
consumed it, so the five per-fold tables never became an out-of-fold table. This
module is that step.

Nothing here is limited to two models. ``group_by`` produces one out-of-fold set
per model in the matrix, and :func:`verify_fold_match` compares every model
against the first, so adding the scalar anchor to the matrix adds a third group
and a third set of fold-identity checks without a special case.

Two guards, both of which have to fail loudly rather than produce a plausible
number:

* **Coverage.** The concatenation must contain each image exactly once and reach
  ``expect_n``. A fold that silently failed leaves a short table whose MAE looks
  perfectly reasonable.
* **Fold matching.** ch03:282 states the ``fold_matched`` requirement as a
  *precondition*, not a property that holds automatically: the paired bootstrap
  and the Wilcoxon test are only valid if the models being compared saw identical
  fold definitions under identical seeds. :func:`verify_fold_match` checks that
  from the recorded split digests and the held-out id sets. When it fails, ch03
  requires the out-of-fold result to be reported as an *unpaired* comparison, so
  the failure is reported rather than raised.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils import read_json, write_json

if TYPE_CHECKING:  # pragma: no cover
    from .predict import PredictionRow

# `panocnn.eval.predict` imports torch at module scope, and `panocnn doctor` is
# meant to run without it. Everything here reads CSV, so the import is deferred
# into the functions that need it and the CLI can name OOFError at import time.

__all__ = [
    "OOFError",
    "FoldMatchReport",
    "OOFGroup",
    "concat_folds",
    "verify_fold_match",
    "aggregate_oof",
]

OOF_SUBSET = "oof"


class OOFError(RuntimeError):
    """Raised when the per-fold tables cannot form a valid out-of-fold set."""


@dataclass(frozen=True, slots=True)
class FoldMatchReport:
    """Whether two or more models may be compared per sample under Protocol B."""

    matched: bool
    models: tuple[str, ...]
    folds: tuple[int, ...]
    violations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "models": list(self.models),
            "folds": list(self.folds),
            "violations": list(self.violations),
        }

    def explain(self) -> str:
        if self.matched:
            return (
                f"fold-matched across {len(self.models)} model(s) over folds "
                f"{list(self.folds)}: paired tests apply"
            )
        return (
            "NOT fold-matched; ch03:1654 requires the out-of-fold result to be reported "
            "as an unpaired comparison, with the reason stated:\n  "
            + "\n  ".join(self.violations)
        )


@dataclass(frozen=True, slots=True)
class OOFGroup:
    """One model's five folds, concatenated."""

    model: str
    cells: tuple[str, ...]
    rows: tuple[PredictionRow, ...]
    path: Path | None = None
    per_fold: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "cells": list(self.cells),
            "n": len(self.rows),
            "per_fold_n": dict(self.per_fold),
            "predictions": str(self.path) if self.path else None,
        }


# --------------------------------------------------------------------------
# Concatenation
# --------------------------------------------------------------------------


def concat_folds(
    runs_dir: str | Path,
    cell_ids: list[str] | tuple[str, ...],
    *,
    subset: str = "test",
    expect_n: int | None = None,
) -> tuple[list[PredictionRow], dict[str, int]]:
    """Concatenate the held-out tables of one model's folds.

    Under Protocol B the held-out fold is materialised as ``test``, so each fold's
    table is ``predictions_test.csv`` covering a different fifth of the population.
    """
    from .predict import read_predictions

    runs_dir = Path(runs_dir)
    rows: list[PredictionRow] = []
    per_fold: dict[str, int] = {}
    seen: dict[str, str] = {}

    for cell_id in cell_ids:
        path = runs_dir / cell_id / f"predictions_{subset}.csv"
        if not path.is_file():
            raise OOFError(
                f"{cell_id}: no {path.name} under {runs_dir / cell_id}. Every fold must have "
                "run `panocnn predict` before the out-of-fold set can be assembled; a missing "
                "fold would leave a short table whose metrics still look reasonable."
            )
        fold_rows = read_predictions(path)
        per_fold[cell_id] = len(fold_rows)

        for row in fold_rows:
            if row.id in seen:
                raise OOFError(
                    f"image {row.id} is held out by both {seen[row.id]} and {cell_id}. "
                    "Protocol B folds are disjoint (ch03:280); overlapping folds mean the "
                    "concatenation is not an out-of-fold set."
                )
            seen[row.id] = cell_id
        rows += fold_rows

    if expect_n is not None and len(rows) != expect_n:
        raise OOFError(
            f"out-of-fold concatenation covers {len(rows)} images but the protocol expects "
            f"{expect_n} (ch03:280 -- every image held out exactly once). Per fold: {per_fold}."
        )

    rows.sort(key=lambda r: r.id)
    return rows, per_fold


# --------------------------------------------------------------------------
# Fold matching
# --------------------------------------------------------------------------


def verify_fold_match(
    runs_dir: str | Path,
    cells_by_model: dict[str, list[str]],
    *,
    subset: str = "test",
) -> FoldMatchReport:
    """Check the precondition for a paired out-of-fold comparison (ch03:282).

    Reported rather than raised: ch03:1654 has a defined behaviour for the failing
    case -- report the comparison as unpaired and say why -- so the caller needs
    the answer, not an exception.
    """
    from .predict import read_predictions

    runs_dir = Path(runs_dir)
    models = tuple(sorted(cells_by_model))
    violations: list[str] = []

    if len(models) < 2:
        return FoldMatchReport(True, models, (), ())

    # Held-out id set and recorded split identity, per (model, fold).
    identity: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for model, cell_ids in cells_by_model.items():
        for cell_id in cell_ids:
            manifest_path = runs_dir / cell_id / "manifest.json"
            manifest = read_json(manifest_path) if manifest_path.is_file() else {}
            split = manifest.get("split") or {}
            fold = split.get("fold")
            if fold is None:
                violations.append(f"{cell_id}: manifest records no split.fold")
                continue

            table = runs_dir / cell_id / f"predictions_{subset}.csv"
            ids = frozenset(r.id for r in read_predictions(table)) if table.is_file() else frozenset()
            identity[model][int(fold)] = {
                "cell": cell_id,
                "ids": ids,
                "split_sha256": split.get("split_sha256"),
                "split_seed": split.get("seed"),
                "protocol": split.get("protocol"),
                "run_seed": manifest.get("seed"),
            }

    fold_sets = {model: set(folds) for model, folds in identity.items()}
    reference_model = models[0]
    for model in models[1:]:
        if fold_sets.get(model) != fold_sets.get(reference_model):
            violations.append(
                f"{model} covers folds {sorted(fold_sets.get(model, ()))} but {reference_model} "
                f"covers {sorted(fold_sets.get(reference_model, ()))}"
            )

    shared = sorted(set.intersection(*fold_sets.values())) if fold_sets else []
    for fold in shared:
        reference = identity[reference_model][fold]
        for model in models[1:]:
            candidate = identity[model][fold]
            for key, label in (
                ("split_sha256", "split file digest"),
                ("split_seed", "split seed"),
                ("protocol", "split protocol"),
                ("run_seed", "run seed"),
            ):
                if reference[key] != candidate[key]:
                    violations.append(
                        f"fold {fold}: {label} differs -- {reference['cell']}={reference[key]!r} "
                        f"vs {candidate['cell']}={candidate[key]!r}"
                    )
            if reference["ids"] != candidate["ids"]:
                only_reference = len(reference["ids"] - candidate["ids"])
                only_candidate = len(candidate["ids"] - reference["ids"])
                violations.append(
                    f"fold {fold}: held-out images differ -- {only_reference} only in "
                    f"{reference['cell']}, {only_candidate} only in {candidate['cell']}"
                )

    return FoldMatchReport(
        matched=not violations,
        models=models,
        folds=tuple(shared),
        violations=tuple(violations),
    )


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def group_cells(sweep: Any) -> dict[str, list[str]]:
    """Cell ids grouped by the sweep's ``aggregate.group_by`` field.

    ``aggregate.group_id`` optionally renames the group, formatted from the same
    matrix coordinates ``cell_id`` uses with dots replaced by underscores. The
    group name becomes an ``oof_<name>`` directory, so two sweeps that cross the
    same models with different settings need it: without a rename A8's arms
    would aggregate into ``oof_m1_scalar`` and overwrite the full-data
    out-of-fold set they are supposed to be read against.
    """
    spec = sweep.aggregate or {}
    key = spec.get("group_by", "_model")
    template = spec.get("group_id")

    grouped: dict[str, list[str]] = defaultdict(list)
    for cell in sweep.cells:
        if template:
            fields = {k.replace(".", "_"): v for k, v in cell.fields}
            try:
                name = template.format(**fields)
            except KeyError as exc:
                raise OOFError(
                    f"sweep {sweep.id}: aggregate.group_id {template!r} refers to "
                    f"{exc.args[0]!r}, which the matrix does not define "
                    f"(available: {sorted(fields)})"
                ) from None
        else:
            name = str(cell.field_value(key))
        grouped[name].append(cell.id)
    return {model: sorted(cells) for model, cells in sorted(grouped.items())}


def aggregate_oof(
    sweep: Any,
    runs_dir: str | Path,
    *,
    subset: str = "test",
) -> dict[str, Any]:
    """Materialise the out-of-fold sets declared by a sweep's ``aggregate`` block.

    Writes ``<runs_dir>/oof_<model>/predictions_oof.csv`` so that every downstream
    reader -- ``evaluate``, ``report``, ``figures`` -- treats an out-of-fold set as
    just another run directory and needs no Protocol B branch.
    """
    from .predict import write_predictions

    spec = sweep.aggregate or {}
    kind = spec.get("kind")
    if kind != "oof_concat":
        raise OOFError(
            f"sweep {sweep.id} declares aggregate.kind={kind!r}; only 'oof_concat' is implemented"
        )

    runs_dir = Path(runs_dir)
    expect_n = spec.get("expect_n")
    cells_by_model = group_cells(sweep)

    groups: list[OOFGroup] = []
    for model, cell_ids in cells_by_model.items():
        rows, per_fold = concat_folds(runs_dir, cell_ids, subset=subset, expect_n=expect_n)
        out_dir = runs_dir / f"oof_{model}"
        path = write_predictions(out_dir / f"predictions_{OOF_SUBSET}.csv", rows)
        groups.append(
            OOFGroup(model=model, cells=tuple(cell_ids), rows=tuple(rows), path=path, per_fold=per_fold)
        )

    match = verify_fold_match(runs_dir, cells_by_model, subset=subset)
    if sweep.fold_matched and not match.matched:
        # Not fatal: ch03:1654 defines what to do instead. But the claim on the
        # sweep file is now false, so it must not survive only in a log line.
        for group in groups:
            write_json(
                (group.path or Path()).parent / "fold_match.json",
                {"declared_fold_matched": True, **match.as_dict()},
            )

    summary = {
        "sweep_id": sweep.id,
        "protocol": sweep.protocol,
        "subset": OOF_SUBSET,
        "expect_n": expect_n,
        "declared_fold_matched": bool(sweep.fold_matched),
        "fold_match": match.as_dict(),
        "paired_tests_apply": match.matched,
        "groups": [g.as_dict() for g in groups],
    }
    write_json(runs_dir / f"oof_{sweep.id}.json", summary)
    return summary
