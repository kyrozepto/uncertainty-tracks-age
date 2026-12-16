"""Sweep specifications: one launcher, many experiments.

The previous codebase encoded each experiment as its own Kaggle launcher file,
53 of them, each a copy of the same runtime block with a different constants
section. Here an experiment group is a YAML file describing its cells, and one
launcher runs any of them.

Two cell-generation forms:

* ``cells:`` -- an explicit list, used by the ablation groups where each arm is
  a named one-factor delta from the reference.
* ``matrix:`` -- a cross product, used by the out-of-fold protocol where the
  cells are (model x fold).

``reuse_run`` matters more than it looks: the reference arm of every ablation
group *is* an already-trained main model. Declaring the reuse collapses the
campaign from 26 nominal cells to 22 actual trainings, and guarantees the arm
being compared against is bit-identical to the one reported in Layer 1.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config import ExperimentConfig, resolve
from ..utils import read_yaml

__all__ = ["SweepError", "Cell", "Sweep", "load_sweep", "expand_cells"]


class SweepError(ValueError):
    """Raised for a malformed or non-conforming sweep specification."""


@dataclass(frozen=True, slots=True)
class Cell:
    """One experiment cell: a config plus how it relates to the reference.

    ``common`` holds overrides shared by every cell in the group -- the protocol
    settings, typically. They are applied *before* the cell's own overrides, so a
    cell can still refine them, and they survive a cell choosing its own base
    config (which is how the out-of-fold matrix pairs each model with each fold).
    """

    id: str
    base: Path
    overrides: tuple[str, ...] = ()
    common: tuple[str, ...] = ()
    reuse_run: str | None = None
    fields: tuple[tuple[str, Any], ...] = ()

    def resolve(self, extra: tuple[str, ...] = ()) -> ExperimentConfig:
        return resolve(self.base, [*self.common, *self.overrides, *extra, f"id={self.id}"])

    def field_value(self, name: str) -> Any:
        """The matrix coordinate this cell sits at, e.g. ``_model`` or ``split.fold``.

        Out-of-fold aggregation groups cells by one of these, so the grouping comes
        from the sweep definition rather than from parsing cell-id strings.
        """
        for key, value in self.fields:
            if key == name:
                return value
        known = ", ".join(k for k, _ in self.fields) or "<none>"
        raise SweepError(
            f"cell {self.id} carries no field {name!r}; available: {known}. "
            "A matrix cell gets its fields from the matrix coordinates; an explicit "
            "cell has to declare them under `fields:`, which is what lets a sweep "
            "that cannot be written as a cross product still aggregate."
        )


@dataclass(frozen=True, slots=True)
class Sweep:
    """A group of cells that share a base configuration and a research question."""

    id: str
    layer: Literal["main", "ablation", "protocol_b"]
    base: Path
    cells: tuple[Cell, ...]
    protocol: str = "A"
    reference_cell: str | None = None
    declared_factor: str | None = None
    significance: Literal["descriptive_only", "inferential"] = "descriptive_only"
    stages: tuple[str, ...] = ("train", "predict", "evaluate")
    comparisons: tuple[tuple[str, str], ...] = ()
    aggregate: dict[str, Any] = field(default_factory=dict)
    fold_matched: bool = False
    report: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def secondary_buckets(self) -> tuple[str, ...]:
        """Age-group labels this sweep pre-registers as its secondary read.

        A4 registers ``["50-60", "60+"]`` (ch03:1417): if resolution acts by losing
        small markers, the effect belongs in the groups where development has
        finished. Naming the groups in the sweep file is what stops them being
        chosen afterwards to match whichever one happened to move.
        """
        return tuple(str(b) for b in (self.report.get("secondary_buckets") or ()))

    def cell(self, cell_id: str) -> Cell:
        for candidate in self.cells:
            if candidate.id == cell_id:
                return candidate
        known = ", ".join(c.id for c in self.cells)
        raise SweepError(f"unknown cell {cell_id!r} in sweep {self.id}; cells: {known}")

    def reference(self) -> Cell | None:
        return self.cell(self.reference_cell) if self.reference_cell else None

    def trainings_required(self) -> int:
        """Cells that actually need a GPU, i.e. excluding reused runs."""
        return sum(1 for c in self.cells if c.reuse_run is None)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_sweep(path: str | Path) -> Sweep:
    """Parse and validate a sweep specification."""
    path = Path(path).resolve()
    document = read_yaml(path)

    spec = document.get("sweep")
    if not isinstance(spec, dict):
        raise SweepError(f"{path}: expected a top-level 'sweep' mapping")

    for required in ("id", "layer", "base"):
        if required not in spec:
            raise SweepError(f"{path}: sweep is missing required key {required!r}")

    root = _repo_root()
    base = _resolve_path(spec["base"], path.parent, root)
    if not base.is_file():
        raise SweepError(f"{path}: base config not found: {base}")

    common = _common_overrides(spec, path, root)
    cells = expand_cells(spec, base, path.parent, root, common)
    if not cells:
        raise SweepError(f"{path}: sweep defines no cells")

    reference_cell = spec.get("reference_cell")
    if reference_cell and reference_cell not in {c.id for c in cells}:
        raise SweepError(f"{path}: reference_cell {reference_cell!r} is not one of the cells")

    significance = spec.get("significance", "descriptive_only")
    comparisons = _parse_comparisons(spec, path, significance)

    return Sweep(
        id=str(spec["id"]),
        layer=spec["layer"],
        base=base,
        cells=tuple(cells),
        protocol=str(spec.get("protocol", "A")),
        reference_cell=reference_cell,
        declared_factor=spec.get("declared_factor"),
        significance=significance,
        stages=tuple(spec.get("stages", ("train", "predict", "evaluate"))),
        comparisons=comparisons,
        aggregate=spec.get("aggregate", {}) or {},
        fold_matched=bool(spec.get("fold_matched")),
        report=_parse_report(spec, path),
        path=path,
    )


def _parse_report(spec: dict[str, Any], path: Path) -> dict[str, Any]:
    """Read the ``report`` block, rejecting bucket labels the metrics never emit.

    A pre-registered secondary read is only pre-registered if something checks it.
    A label typed as ``"50-60y"`` would otherwise sit in the sweep file looking
    authoritative while matching nothing at report time.
    """
    block = spec.get("report") or {}
    if not isinstance(block, dict):
        raise SweepError(f"{path}: 'report' must be a mapping")

    requested = block.get("secondary_buckets") or ()
    if requested:
        from ..config import EvalConfig
        from ..eval.metrics import bucket_label

        legal = {bucket_label(lo, hi) for lo, hi in EvalConfig().buckets}
        unknown = [str(b) for b in requested if str(b) not in legal]
        if unknown:
            raise SweepError(
                f"{path}: report.secondary_buckets names {unknown}, which the configured "
                f"age groups do not produce (available: {sorted(legal)})"
            )
    return dict(block)


def _parse_comparisons(
    spec: dict[str, Any], path: Path, significance: str
) -> tuple[tuple[str, str], ...]:
    """Read declared comparisons, rejecting any that are not pre-registered.

    Validated here, at parse time, so a sweep that would produce an unauthorised
    significance verdict cannot even be launched.
    """
    raw = spec.get("comparisons") or []
    pairs = tuple((str(item["test"]), str(item["baseline"])) for item in raw)

    if significance == "inferential":
        from ..eval.report import SIGNIFICANCE_WHITELIST

        for pair in pairs:
            if pair not in SIGNIFICANCE_WHITELIST:
                allowed = ", ".join(f"{t} vs {b}" for t, b in sorted(SIGNIFICANCE_WHITELIST))
                raise SweepError(
                    f"{path}: comparison {pair[0]} vs {pair[1]} is not pre-registered. "
                    f"ch03:1553-1569 permits significance verdicts for exactly two "
                    f"comparisons ({allowed}); everything else is descriptive."
                )
    elif pairs:
        raise SweepError(
            f"{path}: comparisons are declared but significance is "
            f"{significance!r}; descriptive sweeps carry no comparisons"
        )
    return pairs


def _common_overrides(spec: dict[str, Any], path: Path, root: Path) -> tuple[str, ...]:
    """Overrides every cell inherits, from ``common_config`` and ``common``.

    ``common_config`` names a partial config file -- the protocol definition, in
    practice -- whose leaves become overrides. This is what lets the out-of-fold
    matrix give each cell its own model base while still applying Protocol B's
    split settings to all of them.
    """
    overrides: list[str] = []

    reference = spec.get("common_config")
    if reference:
        source = _resolve_path(reference, path.parent, root)
        if not source.is_file():
            raise SweepError(f"{path}: common_config not found: {source}")
        overrides += [f"{k}={_render(v)}" for k, v in _flatten_yaml(read_yaml(source)).items()]

    overrides += list(_as_overrides(spec.get("common") or {}))
    return tuple(overrides)


def _flatten_yaml(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        if key == "_base_":
            continue
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_yaml(value, dotted))
        else:
            flat[dotted] = value
    return flat


def expand_cells(
    spec: dict[str, Any],
    base: Path,
    spec_dir: Path,
    root: Path,
    common: tuple[str, ...] = (),
) -> list[Cell]:
    """Build the cell list from either an explicit list or a matrix."""
    if "cells" in spec and "matrix" in spec:
        raise SweepError("a sweep declares either 'cells' or 'matrix', not both")

    if "cells" in spec:
        return [_explicit_cell(item, base, spec_dir, root, common) for item in spec["cells"]]
    if "matrix" in spec:
        return _matrix_cells(spec, base, spec_dir, root, common)
    raise SweepError("a sweep must declare either 'cells' or 'matrix'")


def _explicit_cell(
    item: dict[str, Any], base: Path, spec_dir: Path, root: Path, common: tuple[str, ...]
) -> Cell:
    """One cell written out by hand.

    ``fields`` is the coordinate a matrix cell would have been given for free.
    Declaring it is what lets an explicit sweep aggregate: out-of-fold grouping
    reads ``aggregate.group_by`` off the cell rather than parsing its id, and a
    group whose members differ per fold in more than ``split.fold`` -- each fold
    carrying its own base config -- cannot be written as a cross product at all.
    """
    if "id" not in item:
        raise SweepError(f"cell is missing an id: {item}")
    cell_base = (
        _resolve_path(item["base"], spec_dir, root) if item.get("base") else base
    )
    _reject_path_overrides(str(item["id"]), item.get("overrides") or {})

    fields = item.get("fields") or {}
    if not isinstance(fields, dict):
        raise SweepError(f"cell {item['id']}: `fields` must be a mapping, got {fields!r}")

    return Cell(
        id=str(item["id"]),
        base=cell_base,
        overrides=_as_overrides(item.get("overrides") or {}),
        common=common,
        reuse_run=item.get("reuse_run"),
        fields=tuple(sorted(((str(k), v) for k, v in fields.items()), key=lambda kv: kv[0])),
    )


def _matrix_cells(
    spec: dict[str, Any], base: Path, spec_dir: Path, root: Path, common: tuple[str, ...]
) -> list[Cell]:
    """Cross product. Keys starting with ``_`` are meta, the rest are overrides.

    ``_model`` selects the base config for the cell; every other key becomes a
    dotted config override.
    """
    matrix: dict[str, list[Any]] = {k: list(v) for k, v in spec["matrix"].items()}
    template = spec.get("cell_id", "{id}")

    cells: list[Cell] = []
    for combination in itertools.product(*matrix.values()):
        assignment = dict(zip(matrix.keys(), combination, strict=True))

        cell_base = base
        fields: dict[str, Any] = {}
        coordinates: dict[str, Any] = {}
        overrides: dict[str, Any] = {}

        for key, value in assignment.items():
            if key == "_model":
                cell_base = _resolve_path(value, spec_dir, root)
                fields["_model"] = Path(value).stem
                coordinates["_model"] = fields["_model"]
            elif key.startswith("_"):
                fields[key] = value
                coordinates[key] = value
            else:
                overrides[key] = value
                fields[key.replace(".", "_")] = value
                coordinates[key] = value

        cell_id = _format_cell_id(template, fields)
        _reject_path_overrides(cell_id, overrides)
        cells.append(
            Cell(
                id=cell_id,
                base=cell_base,
                overrides=_as_overrides(overrides),
                common=common,
                fields=tuple(sorted(coordinates.items(), key=lambda kv: kv[0])),
            )
        )
    return cells


def _format_cell_id(template: str, fields: dict[str, Any]) -> str:
    try:
        return template.format(**fields)
    except KeyError as exc:
        raise SweepError(
            f"cell_id template {template!r} refers to {exc.args[0]!r}, "
            f"which the matrix does not define (available: {sorted(fields)})"
        ) from None


def _as_overrides(mapping: dict[str, Any]) -> tuple[str, ...]:
    return tuple(f"{key}={_render(value)}" for key, value in mapping.items())


def _reject_path_overrides(cell_id: str, mapping: dict[str, Any]) -> None:
    """A cell may not name its own directories, because it would not keep them.

    Launch-time overrides are applied after a cell's own (see ``Cell.resolve``),
    so ``panocnn.platform.kaggle_overrides`` replaces any ``paths.*`` a cell
    sets. The failure is silent: A4's arms named a resolution directory each,
    and under the launcher all three would have read ``img_384x768`` while still
    passing isolation, since ``data.image_*`` still differed and both keys map to
    the ``resolution`` factor. Directories are launch geometry; a cell states
    what it varies and lets ``PathsConfig`` derive where that lives.
    """
    offenders = sorted(k for k in mapping if str(k).startswith("paths."))
    if offenders:
        raise SweepError(
            f"cell {cell_id} overrides {offenders}, which a launch-time override replaces. "
            "Vary the factor instead -- paths.cache_dir follows data.image_height and "
            "data.image_width from paths.cache_root -- or set the path at launch."
        )


def _render(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(str(v) for v in value) + "]"
    return str(value)


def _resolve_path(value: str, spec_dir: Path, root: Path) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    local = (spec_dir / candidate).resolve()
    return local if local.is_file() else (root / candidate).resolve()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
