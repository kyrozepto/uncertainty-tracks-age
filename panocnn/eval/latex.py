"""LaTeX rows for the thesis tables, generated from the same artifacts.

ch03's Table 3.6 (``tab:test-scenarios``) ships with its MAE, RMSE and R-squared
columns deliberately empty, to be filled in chapter four. Filling them by hand is
the one step in the whole pipeline with no check on it: every digest recorded in
every manifest stops mattering the moment a number is retyped into a ``.tex``
file, and a transposed digit there is invisible.

So the rows are emitted. The cell ids in ``configs/sweeps/*.yaml`` and the run
ids in ``runs/`` are already the same string; this module adds the third link,
from that id to the row code the chapter uses (``S1``, ``A4b``, ``B1``), and
writes the row body for each.

The vocabulary rule applies here as everywhere: output goes through
``write_checked``, so a table that acquired comparative language cannot reach
disk. Nothing generated here contains prose, which is the easiest way to comply.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import EvalConfig
from .metrics import point_metrics
from .stats import bootstrap_ci
from .tables import RunResult, load_runs

__all__ = [
    "ROW_CODES",
    "latex_number",
    "scenario_rows",
    "representation_rows",
    "build_latex_tables",
]

# Run id -> the code chapter three's Table 3.6 gives that row. Reference arms
# reuse a main run rather than retraining an identical configuration, which is
# why several codes map onto one id.
ROW_CODES: tuple[tuple[str, str], ...] = (
    ("S1", "M1_scalar"),
    ("S2", "M2_dldl_fixed"),
    ("S3", "M3_dldl_adaptive"),
    ("A1a", "A1_K101"),
    ("A1b", "M2_dldl_fixed"),
    ("A1c", "A1_K401"),
    ("A2a", "A2_sigma1"),
    ("A2b", "M2_dldl_fixed"),
    ("A2c", "A2_sigma3"),
    ("A3a", "A3_max3"),
    ("A3b", "M3_dldl_adaptive"),
    ("A3c", "A3_max8"),
    ("A4a", "A4_256x512"),
    ("A4b", "A4_320x640"),
    ("A4c", "M2_dldl_fixed"),
    ("A5a", "A5_off"),
    ("A5b", "M2_dldl_fixed"),
    ("B1", "oof_m1_scalar"),
    ("B2", "oof_m2_dldl_fixed"),
    ("B3", "oof_m3_dldl_adaptive"),
)


def latex_number(value: float, digits: int = 3) -> str:
    """A number in Indonesian decimal notation, which the thesis uses throughout.

    ``2.032`` is written ``2{,}032``: the braces keep LaTeX from setting the comma
    as a list separator, which would add spacing after it in maths mode.
    """
    if value != value or math.isinf(value):
        return "--"
    return f"{value:.{digits}f}".replace(".", "{,}")


def _escape(text: str) -> str:
    """Escape the characters a run id can legitimately contain."""
    return str(text).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def scenario_rows(
    runs: dict[str, RunResult],
    cfg: EvalConfig,
    *,
    codes: Sequence[tuple[str, str]] = ROW_CODES,
    digits: int = 3,
) -> list[str]:
    """One ``&``-separated body row per scenario code, in chapter order.

    A code whose run has not been trained yet emits ``--`` rather than being
    skipped, so the emitted table always has the same shape as the one in chapter
    three and a gap is visible as a gap.
    """
    lines: list[str] = []
    for code, run_id in codes:
        run = runs.get(run_id)
        if run is None:
            lines.append(f"{code} & -- & -- & -- \\\\")
            continue

        metrics = point_metrics(
            [r.a for r in run.rows], [r.a_hat for r in run.rows], tolerances=cfg.tolerance_years
        )
        ci = bootstrap_ci(
            run.errors, n_resamples=cfg.bootstrap_n, level=cfg.ci_level, seed=cfg.bootstrap_seed
        )
        mae = (
            f"{latex_number(metrics.mae, digits)} "
            f"[{latex_number(ci.low, digits)}; {latex_number(ci.high, digits)}]"
        )
        lines.append(
            f"{code} & {mae} & {latex_number(metrics.rmse, digits)} "
            f"& {latex_number(metrics.r2, digits)} \\\\"
        )
    return lines


def _representation(
    runs_dir: str | Path, runs: dict[str, RunResult], subset: str, k: int
) -> dict[str, Any]:
    """Ordinality metrics per cell, for the cells `panocnn explain` has run for.

    Computed once and handed to both emitters: the k-neighbour search is the only
    part of this module that costs more than arithmetic, and running it twice to
    fill a table and then its macros would double it for nothing.
    """
    from .explain import features_path, read_features, representation_metrics

    measured: dict[str, Any] = {}
    for run_id in sorted(runs):
        path = features_path(Path(runs_dir) / run_id, subset)
        if not path.is_file():
            continue
        _, features, ages = read_features(path)
        try:
            measured[run_id] = representation_metrics(features, ages.tolist(), k=k)
        except ValueError:
            continue
    return measured


def _chance_comment(measured: dict[str, Any]) -> str:
    """The ratio column's denominator, or a note that it is not a single one.

    Same check the markdown table makes: the arms share a held-out subset, so
    this is one number -- and a comment that asserts it without looking would be
    the kind of claim this module exists to avoid.
    """
    chances = [m.chance_dispersion for m in measured.values()]
    low, high = min(chances), max(chances)
    if high - low > 0.01:
        return (
            f"NOT one value -- {latex_number(low)} to {latex_number(high)} years across "
            "these cells, so each ratio uses its own; the column cannot be read down."
        )
    return f"{latex_number(low)} years for this subset."


def representation_rows(
    measured: dict[str, Any],
    *,
    codes: Sequence[tuple[str, str]] = ROW_CODES,
    digits: int = 3,
) -> list[str]:
    """Body rows for the representation table: code & |rho| & ratio & kNN MAE.

    Only the codes whose run carries a feature dump appear. Unlike the scenario
    table, a missing row is left out rather than emitted as ``--``: this table
    has no pre-registered shape to preserve, and a campaign that ran the
    explanation pass for three cells should not print nineteen empty rows.
    """
    lines: list[str] = []
    for code, run_id in codes:
        metrics = measured.get(run_id)
        if metrics is None:
            continue
        lines.append(
            f"{code} & {metrics.n} & {latex_number(metrics.spearman_pc1, digits)} "
            f"& {latex_number(metrics.dispersion_ratio, digits)} "
            f"& {latex_number(metrics.knn_mae, digits)} \\\\"
        )
    return lines


def _macro_name(run_id: str, field: str) -> str:
    """A LaTeX macro name: letters only, so ``\\panoMTwoDldlFixedMae`` is legal."""
    words = [w for w in run_id.replace("-", "_").split("_") if w]
    digits = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                            "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"})
    camel = "".join(w.capitalize().translate(digits) for w in words)
    return f"pano{camel}{field}"


def macro_definitions(runs: dict[str, RunResult], cfg: EvalConfig, *, digits: int = 3) -> list[str]:
    """``\\newcommand`` per cell and metric, for numbers quoted in running prose.

    A sentence in chapter four saying "MAE turun menjadi X tahun" needs the same
    number as the table. Defining it once means the two cannot disagree.
    """
    lines: list[str] = []
    for run in sorted(runs.values(), key=lambda r: r.id):
        metrics = point_metrics(
            [r.a for r in run.rows], [r.a_hat for r in run.rows], tolerances=cfg.tolerance_years
        )
        for field, value in (
            ("Mae", metrics.mae),
            ("Rmse", metrics.rmse),
            ("Rtwo", metrics.r2),
            ("N", float(metrics.n)),
        ):
            rendered = str(metrics.n) if field == "N" else latex_number(value, digits)
            lines.append(f"\\newcommand{{\\{_macro_name(run.id, field)}}}{{{rendered}}}")
    return lines


def representation_macros(measured: dict[str, Any], *, digits: int = 3) -> list[str]:
    """``\\newcommand`` per cell for the ordinality numbers quoted in prose.

    Same reason as ``macro_definitions``: a sentence in chapter four that names
    the rank correlation and a table that prints it have to be the same number,
    and the only way to guarantee that is for there to be one number.
    """
    lines: list[str] = []
    for run_id in sorted(measured):
        metrics = measured[run_id]
        for field, value in (
            ("RepSpearman", metrics.spearman_pc1),
            ("RepPconeVar", metrics.pc1_variance),
            ("RepDispersion", metrics.neighbour_dispersion),
            ("RepChance", metrics.chance_dispersion),
            ("RepRatio", metrics.dispersion_ratio),
            ("RepKnnMae", metrics.knn_mae),
        ):
            lines.append(
                f"\\newcommand{{\\{_macro_name(run_id, field)}}}{{{latex_number(value, digits)}}}"
            )
    return lines


def build_latex_tables(
    runs_dir: str | Path,
    cfg: EvalConfig,
    *,
    subset: str = "test",
    codes: Sequence[tuple[str, str]] = ROW_CODES,
    representation_k: int = 10,
) -> str:
    """The complete generated ``.tex`` fragment."""
    runs = load_runs(runs_dir, subset=subset)
    if not runs:
        raise FileNotFoundError(
            f"no prediction tables under {runs_dir}; run `panocnn predict` for each cell first"
        )

    known = {run_id for _, run_id in codes}
    unmapped = sorted(set(runs) - known)

    lines = [
        "% Generated by `panocnn report --format latex`. Do not edit by hand:",
        "% every number here is recomputed from runs/<cell>/predictions_<subset>.csv,",
        "% and editing this file breaks the only link between the thesis tables and",
        "% the artifacts the manifests hash.",
        f"% subset: {subset}; cells read: {len(runs)}; bootstrap B={cfg.bootstrap_n}, "
        f"level={cfg.ci_level:g}.",
        "",
        "% --- Table 3.6 body rows (tab:test-scenarios): code & MAE [95% CI] & RMSE & R2",
        *scenario_rows(runs, cfg, codes=codes),
        "",
        "% --- Macros for numbers quoted in running prose",
        *macro_definitions(runs, cfg),
    ]

    # Exploratory, and present only for the cells notebook 06 was run for. The
    # k-neighbour search reads the feature dumps, which is the one part of this
    # module that touches a file other than the prediction tables.
    measured = _representation(runs_dir, runs, subset, representation_k)
    if measured:
        lines += [
            "",
            "% --- Representation ordinality (exploratory): code & n & rho age~PC1 (abs) "
            "& dispersion ratio & kNN MAE",
            f"% k = {min(m.k for m in measured.values())} neighbours in the pooled feature "
            f"space (d = {sorted({m.dim for m in measured.values()})}), not in any projection.",
            f"% chance dispersion: {_chance_comment(measured)}",
            *representation_rows(measured, codes=codes),
            "",
            "% --- Macros for the ordinality numbers",
            *representation_macros(measured),
        ]

    if unmapped:
        lines += [
            "",
            "% Cells present in runs/ but not mapped to a chapter row code:",
            *[f"%   {_escape(cell)}" for cell in unmapped],
        ]
    return "\n".join(lines) + "\n"


def cell_codes() -> dict[str, list[str]]:
    """Run id -> the chapter row codes it fills. Several codes share a reused run."""
    mapping: dict[str, list[str]] = {}
    for code, run_id in ROW_CODES:
        mapping.setdefault(run_id, []).append(code)
    return mapping


def unknown_cells(runs: dict[str, Any]) -> list[str]:
    return sorted(set(runs) - {run_id for _, run_id in ROW_CODES})
