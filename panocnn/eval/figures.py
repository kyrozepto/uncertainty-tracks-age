"""Figures for chapter four.

Two groups, and they exist for different reasons.

**Data exploration.** ch03:147 is explicit that the age distribution, the sex
distribution, and age by sex belong in chapter four rather than in the
methodology, because they are exploration results and not method. Nothing in this
codebase produced them.

**Results.** ch03:1613 requires the saturation fraction to be reported "beserta
histogram sebarannya" -- the fraction was computed and the histogram was not. The
predicted distribution curves are the other required one: the whole argument of
the thesis is that the model outputs a distribution rather than a number, and no
figure showed that distribution. They read ``distributions_<subset>.npz``, which
is why ``predict --save-distributions`` has to be set before the campaign runs.

Every figure is written as PDF, because the thesis includes its figures with
``\\includegraphics`` and a vector figure is the only kind that survives being
scaled into a column. Style is deliberately plain: no colour that carries meaning
on its own, since the printed thesis is greyscale, and no chart junk.

matplotlib is imported inside the functions. It is a declared dependency, but
keeping it out of module scope means ``panocnn report`` on a headless machine
does not pay for a backend it never uses.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import EvalConfig

__all__ = [
    "FIGURE_EXT",
    "age_distribution_figure",
    "sex_distribution_figure",
    "age_by_sex_figure",
    "training_curve_figure",
    "prediction_scatter_figure",
    "residual_figure",
    "bucket_mae_figure",
    "bucket_spread_figure",
    "sigma_histogram_figure",
    "distribution_examples_figure",
    "calibration_figure",
    "coverage_gap_figure",
    # The manifold band: what the axis was measured from, and what it did.
    "manifold_trajectory_figure",
    "arc_length_figure",
    "warp_rate_figure",
    "grid_density_figure",
    "warped_target_figure",
    # Cross-cell: the campaign read as groups rather than as one run at a time.
    "architecture_figure",
    "preprocessing_panel_figure",
    "forest_figure",
    "seed_variance_figure",
    "ablation_panel_figure",
    "cumulative_error_figure",
    "sigma_error_figure",
    "risk_coverage_figure",
    "bland_altman_figure",
    "paired_delta_figure",
    "fold_mae_figure",
    "sex_mae_figure",
    "sigma_by_group_figure",
    "saturation_curve_figure",
    "cost_figure",
    # Representation and qualitative, from artifacts `panocnn explain` writes.
    "embedding_figure",
    "embedding_panel_figure",
    "gradcam_panel_figure",
    "qualitative_cases_figure",
    "build_figures",
    "run_title",
]

FIGURE_EXT = "pdf"

# Series separate by luminance first and by hue second: near-black for the
# reference series, one muted accent for the series a figure is about. A page
# photocopied in black and white still reads, and nothing depends on a reader
# telling two mid-greys apart -- which is what the hatch fills used to be for,
# and what made a panel of more than three arms unreadable.
_INK = "#1a1a1a"
_ACCENT = "#2f5d8a"
_GREYS = (_INK, "#7d7d7d", "#bfbfbf", _ACCENT, "#9c6b4f")

# The three formulations carry the colours of the defence slides and the MICCAI
# poster, so a reader who has met one does not relearn which hue is which model:
# scalar grey, fixed width blue, adaptive width orange. Grey and orange print at
# nearly one luminance, so no figure here separates them by hue alone.
# `figures/thesis_style.py` in the thesis tree holds the same three values.
_C_SCALAR = "#8a8a8a"
_C_FIXED = "#3b6fb6"
_C_ADAPT = "#e07b28"
# Female and male, as the poster draws them.
_SEX_COLOURS = {"F": "#c05a8f", "M": "#3b6fb6"}

# The thesis page is A4 with a 4 cm left margin and 2.5 cm elsewhere, so the
# text block is 14.5 cm wide. Every figure is drawn at that width or narrower
# and included with ``width=\\textwidth``: the scale factor is then exactly one,
# and 8 pt in the figure is 8 pt on the page. A figure drawn wider and scaled
# down by \\includegraphics arrives with labels smaller than its neighbour's,
# which is the single most visible difference between a generated figure and a
# typeset one.
TEXT_WIDTH_IN = 5.71
HALF_WIDTH_IN = 2.78

# Every predicted distribution in the thesis is drawn on this age axis, whatever
# figure it appears in and whatever the cell's bin count is. Fitting each panel
# to the mass its own curve carries is what makes a wide prediction and a narrow
# one the same size on the page, and the width of the curve is the one thing
# these figures exist to let a reader compare. The bin grid runs to 100 and the
# oldest subject in the population is 88,16 years, so 90 covers the support
# without leaving a tenth of every panel empty.
AGE_AXIS_MAX = 90.0

# Applied once per figure rather than through a style sheet file, so a caller
# that imports one figure function gets the same figure the campaign does.
_STYLE = {
    # The body text is set by ``newtxtext``. STIXGeneral is Times-metric and
    # ships inside matplotlib, so a Kaggle session with no fonts installed still
    # matches the page; the named faces are preferred where they exist.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#d8d8d8",
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.4,
    "legend.columnspacing": 1.2,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    "patch.linewidth": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    # Type 42 rather than the Type 3 matplotlib writes by default: the text
    # inside the figure stays selectable and searchable in the compiled thesis,
    # and Type 3 is the one embedding a submission portal is likely to reject.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}

# Run ids are directory names; the thesis names the same cells S1..S3 (protocol A),
# B1..B3 (protocol B), and by the factor varied for the ablation arms. A figure
# titled ``oof_m2_dldl_fixed`` forces the reader to carry a second vocabulary, so
# the title carries the thesis label and the run id stays in the file name.
_RUN_TITLES = {
    "M1_scalar": "S1 regresi skalar",
    "M2_dldl_fixed": "S2 DLDL berlebar tetap",
    "M3_dldl_adaptive": "S3 DLDL berlebar adaptif",
    "A1_K101": "A1  K = 101",
    "A1_K301": "A1  K = 301",
    "A1_K401": "A1  K = 401",
    "A1_K501": "A1  K = 501",
    "A2_sigma1": "A2  σ = 1,0",
    "A2_sigma3": "A2  σ = 3,0",
    "A3_max3": "A3  σ maks = 3",
    "A3_max8": "A3  σ maks = 8",
    "A4_256x512": "A4  resolusi 256×512",
    "A4_320x640": "A4  resolusi 320×640",
    "A5_off": "A5  augmentasi nonaktif",
    "A6_K301": "A6  K = 301, lebar adaptif",
    "A6_K401": "A6  K = 401, lebar adaptif",
    "A7_K301": "A7  K = 301, lebar adaptif, σ maks = 8",
    "A7_K401": "A7  K = 401, lebar adaptif, σ maks = 8",
    "R1_seed1337": "R1  seed 1337",
    "R1_seed2718": "R1  seed 2718",
    "R2_seed1337": "R2  seed 1337, lebar adaptif",
    "R2_seed2718": "R2  seed 2718, lebar adaptif",
    "R3_seed1337": "R3  seed 1337, regresi skalar",
    "R3_seed2718": "R3  seed 2718, regresi skalar",
    "R4_seed1337": "R4  seed 1337, K = 401",
    "R4_seed2718": "R4  seed 2718, K = 401",
    "oof_a8_m1_scalar_f25": "B1 regresi skalar, fraksi 0,25, out-of-fold",
    "oof_a8_m2_dldl_fixed_f25": "B2 DLDL berlebar tetap, fraksi 0,25, out-of-fold",
    "oof_a8_m3_dldl_adaptive_f25": "B3 DLDL berlebar adaptif, fraksi 0,25, out-of-fold",
    "oof_a8_m1_scalar_f50": "B1 regresi skalar, fraksi 0,5, out-of-fold",
    "oof_a8_m2_dldl_fixed_f50": "B2 DLDL berlebar tetap, fraksi 0,5, out-of-fold",
    "oof_a8_m3_dldl_adaptive_f50": "B3 DLDL berlebar adaptif, fraksi 0,5, out-of-fold",
    "oof_m1_scalar": "B1 regresi skalar, out-of-fold",
    "oof_m2_dldl_fixed": "B2 DLDL berlebar tetap, out-of-fold",
    "oof_m3_dldl_adaptive": "B3 DLDL berlebar adaptif, out-of-fold",
}

_FOLD_STEMS = {
    "m1_scalar": "B1 regresi skalar",
    "m2_dldl_fixed": "B2 DLDL berlebar tetap",
    "m3_dldl_adaptive": "B3 DLDL berlebar adaptif",
    "a8_m1_scalar_f25": "B1 regresi skalar, fraksi 0,25",
    "a8_m2_dldl_fixed_f25": "B2 DLDL berlebar tetap, fraksi 0,25",
    "a8_m3_dldl_adaptive_f25": "B3 DLDL berlebar adaptif, fraksi 0,25",
    "a8_m1_scalar_f50": "B1 regresi skalar, fraksi 0,5",
    "a8_m2_dldl_fixed_f50": "B2 DLDL berlebar tetap, fraksi 0,5",
    "a8_m3_dldl_adaptive_f50": "B3 DLDL berlebar adaptif, fraksi 0,5",
}


def run_title(run_id: str) -> str:
    """The label the thesis uses for a run, falling back to the run id itself."""
    if run_id in _RUN_TITLES:
        return _RUN_TITLES[run_id]
    stem, _, fold = run_id.rpartition("_fold")
    if fold.isdigit() and stem in _FOLD_STEMS:
        return f"{_FOLD_STEMS[stem]}, fold {fold}"
    return run_id


def _style():
    """Set the shared look, and hand back the pyplot module that carries it."""
    import matplotlib

    matplotlib.use("Agg")  # no display on Kaggle or CI
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(_STYLE)
    return plt


def _fit(width: float, height: float) -> tuple[float, float]:
    """Shrink a figure asked for wider than the text block, aspect kept.

    A caller that asks for seven inches is asking for a shape, not for a page
    wider than the thesis has. Scaling both sides here keeps that shape and
    leaves ``\\includegraphics[width=\\textwidth]`` at a scale factor of one;
    scaling in LaTeX instead would shrink the labels with it.
    """
    if width <= TEXT_WIDTH_IN:
        return width, height
    return TEXT_WIDTH_IN, height * TEXT_WIDTH_IN / width


def _fold_group_label(label: str) -> str:
    """The short form of a fold group's name: its code, then what marks it out.

    ``label`` is the thesis title of the pooled run, so it reads "B1 regresi
    skalar, fraksi 0,25, out-of-fold". Six of those across the text width run
    into one another, and every group in the figure is out-of-fold, so only the
    code and the training fraction survive here; the caption carries the rest.
    """
    code = label.split(" ", 1)[0]
    if not (len(code) == 2 and code[0] == "B" and code[1].isdigit()):
        code = label
    return f"{code}\nfraksi 0,25" if "fraksi" in label else code


def _figure(width: float = TEXT_WIDTH_IN, height: float = 3.4):
    plt = _style()
    figure, axes = plt.subplots(figsize=_fit(width, height), layout="constrained")
    return figure, axes


def _grid(rows: int, cols: int, width: float, height: float, **kwargs: Any):
    """A panel of axes. Used wherever one factor per panel beats one file per arm."""
    plt = _style()
    figure, axes = plt.subplots(
        rows, cols, figsize=_fit(width, height), squeeze=False,
        layout="constrained", **kwargs,
    )
    return figure, axes


def _save(figure: Any, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A figure built by `_figure` or `_grid` already carries the constrained
    # engine, and calling tight_layout on top of it warns and then undoes it.
    # The few schematics that lay themselves out by hand still want it.
    if figure.get_layout_engine() is None:
        figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return path


# --------------------------------------------------------------------------
# The projection panels: embedding and manifold trajectory share one look
# --------------------------------------------------------------------------
# A projection panel is not a plot of two quantities, and every piece of axis
# furniture it borrows from one -- spines, ticks, "t-SNE 1" on an axis with no
# unit, a full-height colour bar competing with the points for the reader's
# attention -- says the opposite. What the reader has to be able to do here is
# tell two points' colours apart. Everything below serves that and nothing else,
# and it lives in helpers rather than in each function so that the map notebook
# 05 writes and the map notebook 08 writes cannot drift apart.

# Both ends of a sequential map are lost on white paper: the pale end of
# ``magma`` reads as background, and the darkest end of any of them closes up
# against the marker edge. Trimming the ramp costs a little of the range and
# buys back the two extremes as *visible* colours -- which is the whole job of
# the panel, since the oldest and the youngest subjects are exactly the points a
# reader goes looking for. Monotone lightness survives the trim, so a greyscale
# print still orders correctly.
_CMAP_TRIM = {
    "viridis": (0.00, 0.92),
    "magma": (0.08, 0.90),
    "plasma": (0.02, 0.92),
    "cividis": (0.00, 1.00),
}


def _projection_cmap(name: str) -> Any:
    """The named colormap with its illegible ends trimmed off."""
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    low, high = _CMAP_TRIM.get(name, (0.0, 1.0))
    base = colormaps[name]
    if (low, high) == (0.0, 1.0):
        return base
    return LinearSegmentedColormap.from_list(f"{name}_trim", base(np.linspace(low, high, 256)))


def _projection_marker(n: int) -> tuple[float, float]:
    """``(size, alpha)`` for ``n`` points, so 500 and 4000 both read as points.

    One size does not serve both callers: the report panels draw a 521-image
    test subset and the warp panels draw a 4161-image training subset, and a
    marker that separates the first turns the second into a solid mass.
    """
    if n <= 900:
        return 17.0, 0.90
    if n <= 2500:
        return 11.0, 0.80
    return 6.5, 0.65


def _projection_axes(axes: Any, method: str = "") -> None:
    """Strip the furniture a projection has no right to, and square the aspect.

    Equal aspect because the two coordinates come out of one decomposition and
    are in the same arbitrary unit: stretching one of them to fill a rectangle
    invents a shape the data does not have.
    """
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.grid(False)
    axes.set_aspect("equal", adjustable="box")
    axes.margins(0.06)
    if method:
        axes.set_xlabel(f"Proyeksi {method}")


def _projection_colorbar(figure: Any, axes: Any, mappable: Any, label: str) -> Any:
    """A slim, unframed bar beside the map rather than a second panel next to it.

    Placed in an inset bound to the axes rather than allocated by the layout
    engine: the map is drawn at equal aspect, so the axes box is squared *after*
    the layout has been decided, and a bar sized against the pre-squared box
    overshoots it at both ends.
    """
    bar = figure.colorbar(mappable, cax=axes.inset_axes((1.025, 0.0, 0.022, 1.0)))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2.0, width=0.5, pad=2.0)
    bar.set_label(label)
    return bar


def _mae_interval(errors: Sequence[float], cfg: EvalConfig) -> Any:
    """The same bootstrap the tables use, so a figure and a table cannot disagree."""
    from .stats import bootstrap_ci

    return bootstrap_ci(
        errors, n_resamples=cfg.bootstrap_n, level=cfg.ci_level, seed=cfg.bootstrap_seed
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _num(value: float, digits: int = 2) -> str:
    """A number written the way the surrounding prose writes it: decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def _comma_ticks(axes: Any, which: str = "y") -> None:
    """Decimal comma on the tick labels, for the same reason as ``_num``."""
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda value, _pos: f"{value:g}".replace(".", ","))
    (axes.yaxis if which == "y" else axes.xaxis).set_major_formatter(formatter)


def _age_limits(centres: Sequence[float]) -> tuple[float, float]:
    """The common age axis, clipped to the bin grid a cell actually carries."""
    return float(centres[0]), min(float(centres[-1]), AGE_AXIS_MAX)


def _bucket_errors(rows: Sequence[Any], low: float | None, high: float | None) -> list[float]:
    """The absolute errors of one age group, on the report's own boundaries."""
    from .metrics import in_bucket

    return [abs(r.a_hat - r.a) for r in rows if in_bucket(r.a, low, high)]


def _formulation_colour(rows: Sequence[Any]) -> str:
    """The colour of the formulation a run's predictions came from.

    Read off the predictions rather than the run id: an adaptive arm carries a
    learned width, a fixed-width arm a spread without one, and the scalar model
    neither, whatever the ablation that produced it was called.
    """

    def present(row: Any, name: str) -> bool:
        value = getattr(row, name, None)
        return value is not None and not math.isnan(value)

    if any(present(r, "sigma") for r in rows):
        return _C_ADAPT
    if any(present(r, "s") for r in rows):
        return _C_FIXED
    return _C_SCALAR


def _series_colour(index: int, total: int) -> str:
    """Near-black for the first series, the accent for the last, greys between.

    The reading a cross-model figure supports is a comparison against the
    scalar baseline, which is drawn first, and the adaptive model the chapter
    argues for, which is drawn last. Colour marks those two and nothing else.
    """
    if index == 0:
        return _INK
    if index == total - 1 and total > 1:
        return _ACCENT
    return _GREYS[1 + (index - 1) % 2]


# --------------------------------------------------------------------------
# Data exploration (ch03:147 defers these here)
# --------------------------------------------------------------------------


def age_distribution_figure(ages: Sequence[float], path: str | Path, *, bins: int = 40) -> Path:
    """Histogram of chronological age, with the mean and median marked.

    Both markers, because the gap between them is the finding: ch03:145 reads the
    right skew off exactly that difference, and it is what motivates reporting
    per-group error rather than an aggregate.
    """
    figure, axes = _figure()
    axes.hist(ages, bins=bins, color=_GREYS[2], edgecolor=_GREYS[1], linewidth=0.5)

    mean = sum(ages) / len(ages)
    ordered = sorted(ages)
    median = ordered[len(ordered) // 2]

    axes.axvline(mean, color=_INK, linestyle="--", linewidth=1.2, label=f"rerata = {_num(mean, 2)}")
    axes.axvline(median, color=_INK, linestyle=":", linewidth=1.2, label=f"median = {_num(median, 2)}")
    axes.set_xlabel("Usia kronologis (tahun)")
    axes.set_ylabel("Jumlah citra")
    axes.legend(frameon=False)
    return _save(figure, path)


def sex_distribution_figure(sexes: Sequence[str], path: str | Path) -> Path:
    """Counts per recorded sex, annotated with the share of the population."""
    counts: dict[str, int] = {}
    for sex in sexes:
        counts[sex] = counts.get(sex, 0) + 1
    labels = sorted(counts)
    total = sum(counts.values())

    figure, axes = _figure(4.6, 3.4)
    bars = axes.bar(
        labels,
        [counts[label] for label in labels],
        color=[_SEX_COLOURS.get(label, _GREYS[1]) for label in labels],
        edgecolor="none",
    )
    for label, bar in zip(labels, bars, strict=True):
        axes.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{counts[label]:,}".replace(",", ".")
            + f"\n({_num(100.0 * counts[label] / total, 2)}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes.set_xlabel("Jenis kelamin")
    axes.set_ylabel("Jumlah citra")
    axes.margins(y=0.18)
    return _save(figure, path)


def age_by_sex_figure(ages: Sequence[float], sexes: Sequence[str], path: str | Path) -> Path:
    """Age distribution split by sex: boxes for the summary, points for the spread."""
    groups: dict[str, list[float]] = {}
    for sex, age in zip(sexes, ages, strict=True):
        groups.setdefault(sex, []).append(age)
    labels = sorted(groups)

    figure, axes = _figure(5.4, 3.8)
    boxes = axes.boxplot(
        [groups[label] for label in labels],
        tick_labels=labels,
        showmeans=True,
        widths=0.5,
        patch_artist=True,
        boxprops={"facecolor": _GREYS[2], "edgecolor": "black"},
        medianprops={"color": "black", "linewidth": 1.4},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.4},
    )
    for label, box in zip(labels, boxes["boxes"], strict=True):
        box.set_facecolor(_SEX_COLOURS.get(label, _GREYS[2]))
        box.set_alpha(0.55)
    axes.set_xlabel("Jenis kelamin")
    axes.set_ylabel("Usia kronologis (tahun)")
    return _save(figure, path)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def training_curve_figure(history: Sequence[dict[str, str]], path: str | Path) -> Path:
    """Loss on the left axis, validation MAE on the right, best epoch marked.

    Two axes because the loss and the selection metric are on different scales,
    and the epoch actually selected is the one the reported checkpoint came from
    (ch03:304) -- a curve that does not show it invites reading the last epoch as
    the reported one.
    """
    epochs = [int(row["epoch"]) for row in history]
    train = [float(row["train_loss"]) for row in history]
    validation = [float(row["val_loss"]) for row in history]
    mae = [float(row["val_mae"]) for row in history]

    figure, axes = _figure(TEXT_WIDTH_IN, 2.9)
    axes.plot(epochs, train, color=_INK, linewidth=1.1, label="loss latih")
    axes.plot(epochs, validation, color=_GREYS[1], linewidth=1.1, label="loss validasi")
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Loss")
    axes.set_xlim(min(epochs), max(epochs))
    _comma_ticks(axes)

    # The selection metric is the accent, and its axis is coloured to match:
    # two y axes with black labels on both make a reader trace a curve to an
    # axis by eye, and the trace is wrong as often as it is right.
    right = axes.twinx()
    right.plot(epochs, mae, color=_ACCENT, linewidth=1.1, label="MAE validasi")
    right.set_ylabel("MAE validasi (tahun)", color=_ACCENT)
    right.tick_params(axis="y", colors=_ACCENT, labelsize=8.0)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color(_ACCENT)
    right.spines["right"].set_linewidth(0.6)
    right.grid(False)
    _comma_ticks(right)

    best = min(range(len(mae)), key=lambda i: mae[i])
    right.axvline(epochs[best], color=_ACCENT, linewidth=0.7, linestyle=(0, (4, 3)), alpha=0.8)
    right.plot(epochs[best], mae[best], marker="o", markersize=4.5, color=_ACCENT, zorder=5)
    right.annotate(
        f"epoch terpilih {epochs[best]}, MAE {_num(mae[best], 3)}",
        xy=(epochs[best], mae[best]),
        xytext=(-6, 12),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=_ACCENT,
    )

    handles = axes.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    labels = axes.get_legend_handles_labels()[1] + right.get_legend_handles_labels()[1]
    axes.legend(
        handles, labels,
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.12),
        mode="expand", ncol=3, borderaxespad=0.0,
    )
    return _save(figure, path)


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def prediction_scatter_figure(
    rows: Sequence[Any], path: str | Path, *, title: str = "", colour: str | None = None
) -> Path:
    """Predicted against actual age, with the identity line.

    The identity line rather than a fitted regression line: the question is
    whether predictions land on the truth, not how well a line through them fits.
    Regression toward the mean shows up as the cloud crossing the diagonal, which
    is the pattern ch03:1550 anticipates for older subjects.
    """
    actual = [r.a for r in rows]
    predicted = [r.a_hat for r in rows]
    low = min(min(actual), min(predicted))
    high = max(max(actual), max(predicted))

    pad = 0.03 * (high - low)
    mae = _mean([abs(p - a) for a, p in zip(actual, predicted, strict=True)])

    figure, axes = _figure(HALF_WIDTH_IN, HALF_WIDTH_IN)
    # Rasterised points, vector everything else: a scatter of several hundred
    # cases written as paths is a megabyte of PDF that a printer renders one
    # circle at a time, and at 600 dpi the dots are indistinguishable from it.
    axes.scatter(
        actual, predicted, s=5, alpha=0.45, color=colour or _formulation_colour(rows),
        edgecolors="none", rasterized=True, zorder=2,
    )
    axes.plot([low, high], [low, high], color=_INK, linewidth=0.9, zorder=3)
    axes.set_xlabel("Usia sebenarnya (tahun)")
    axes.set_ylabel("Usia prediksi (tahun)")
    axes.set_xlim(low - pad, high + pad)
    axes.set_ylim(low - pad, high + pad)
    axes.set_aspect("equal", adjustable="box")
    axes.grid(True, axis="both")
    # The identity line is only readable as a claim beside the number it
    # summarises, and a reader comparing two appendix panels reads that number
    # before the cloud.
    axes.text(
        0.04, 0.96, f"MAE = {_num(mae, 3)} tahun\nn = {len(actual)}",
        transform=axes.transAxes, va="top", ha="left", fontsize=7.5, color=_INK,
    )
    if title:
        axes.set_title(title, fontsize=8.5, color=_GREYS[1])
    return _save(figure, path)


def residual_figure(rows: Sequence[Any], path: str | Path, *, colour: str | None = None) -> Path:
    """Signed residual against age, with a zero line and per-decade means.

    Signed rather than absolute: the direction is the diagnostic. A model that
    predicts young for old subjects produces a downward drift, which an absolute
    error plot cannot show.
    """
    ages = [r.a for r in rows]
    residuals = [r.a_hat - r.a for r in rows]

    # Drawn at the same size as the scatter it is printed beside, so a pair
    # included at one width comes out at one scale and one label size.
    figure, axes = _figure(HALF_WIDTH_IN, HALF_WIDTH_IN)
    axes.scatter(
        ages, residuals, s=5, alpha=0.4, color=colour or _formulation_colour(rows),
        edgecolors="none", rasterized=True, zorder=2,
    )
    axes.axhline(0.0, color=_GREYS[1], linewidth=0.8, zorder=3)

    edges = list(range(0, 100, 10))
    centers, means = [], []
    for low in edges:
        chunk = [e for a, e in zip(ages, residuals, strict=True) if low <= a < low + 10]
        if chunk:
            centers.append(low + 5)
            means.append(sum(chunk) / len(chunk))
    axes.plot(centers, means, color=_INK, marker="o", markersize=3.5, linewidth=1.3,
              label="rata-rata per dekade", zorder=4)

    axes.set_xlabel("Usia sebenarnya (tahun)")
    axes.set_ylabel("Kesalahan bertanda (tahun)")
    _comma_ticks(axes)
    axes.legend(loc="lower left", fontsize=7.5)
    return _save(figure, path)


def bucket_mae_figure(
    per_model: dict[str, Sequence[Any]],
    cfg: EvalConfig,
    path: str | Path,
    *,
    intervals: bool = False,
) -> Path:
    """Grouped bars of MAE per age group, one group of bars per model.

    Bars carry the thesis label rather than the run id, and the legend sits
    above the axes rather than inside them: a legend placed in the data area of
    a bar chart covers the tallest group, which is the group this figure exists
    to show.
    """
    from .metrics import bucket_metrics

    labels = [b.label for b in bucket_metrics([25.0], [25.0], cfg.buckets)]
    models = list(per_model)
    width = 0.78 / max(1, len(models))

    figure, axes = _figure(TEXT_WIDTH_IN, 3.2)
    for index, model in enumerate(models):
        rows = per_model[model]
        values, lows, highs = [], [], []
        for low, high in cfg.buckets:
            errors = _bucket_errors(rows, low, high)
            if not errors:
                values.append(math.nan)
                lows.append(0.0)
                highs.append(0.0)
                continue
            estimate, floor, ceiling = _interval_triple(errors, cfg)
            values.append(estimate)
            lows.append(estimate - floor)
            highs.append(ceiling - estimate)
        positions = [i - 0.39 + width * (index + 0.5) for i in range(len(labels))]
        axes.bar(
            positions,
            values,
            yerr=[lows, highs] if intervals else None,
            width=width,
            label=run_title(model),
            color=_formulation_colour(rows),
            edgecolor="none",
            ecolor=_INK,
            error_kw={"elinewidth": 0.9, "capthick": 0.7},
            capsize=2 if intervals else 0,
        )

    axes.set_xticks(range(len(labels)), labels)
    axes.set_xlabel("Kelompok usia (tahun)")
    axes.set_ylabel("MAE (tahun)")
    _comma_ticks(axes)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.12),
        mode="expand",
        ncol=min(3, max(1, len(models))),
        borderaxespad=0.0,
    )
    return _save(figure, path)


def bucket_spread_figure(
    per_model: dict[str, Sequence[Any]], cfg: EvalConfig, path: str | Path
) -> Path:
    """Every configuration's MAE per age group, one dot each, main models named.

    The census version of ``bucket_mae_figure``. Eighteen configurations drawn as
    grouped bars is eighteen bars per age group and a legend taller than the
    axes; the reading those arms support is the *spread* within an age group and
    whether the three main models sit inside it, which is what a strip of dots
    shows and a bar chart cannot.
    """
    from .metrics import bucket_metrics

    labels = [b.label for b in bucket_metrics([25.0], [25.0], cfg.buckets)]
    models = list(per_model)
    named = {name: index for index, name in enumerate(MAIN_CELLS)}

    figure, axes = _figure(TEXT_WIDTH_IN, 3.2)
    for model in models:
        rows = per_model[model]
        values = [
            b.mae
            for b in bucket_metrics([r.a for r in rows], [r.a_hat for r in rows], cfg.buckets)
        ]
        if model in named:
            axes.plot(
                range(len(labels)),
                values,
                marker="o",
                markersize=5,
                linewidth=1.0,
                color=_series_colour(named[model], len(named)),
                label=run_title(model),
                zorder=4,
            )
        else:
            # The other arms carry no line: they are a background the three main
            # models are read against, not a series anyone traces across groups.
            axes.plot(
                range(len(labels)),
                values,
                linestyle="none",
                marker="o",
                markersize=3,
                markerfacecolor="none",
                markeredgecolor=_GREYS[2],
                markeredgewidth=0.7,
                zorder=2,
            )

    others = len(models) - sum(1 for m in models if m in named)
    if others:
        from matplotlib.lines import Line2D

        handles, texts = axes.get_legend_handles_labels()
        handles.append(
            Line2D([], [], linestyle="none", marker="o", markersize=3,
                   markerfacecolor="none", markeredgecolor=_GREYS[2], markeredgewidth=0.7)
        )
        # Unnumbered on purpose: the campaign grows an arm and the caption in
        # the chapter is then the only place a count has to be corrected.
        texts.append("konfigurasi lain")
        axes.legend(
            handles, texts, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.12),
            mode="expand", ncol=min(4, len(texts)), borderaxespad=0.0,
        )

    axes.set_xticks(range(len(labels)), labels)
    axes.set_xlabel("Kelompok usia (tahun)")
    axes.set_ylabel("MAE (tahun)")
    _comma_ticks(axes)
    return _save(figure, path)


def sigma_histogram_figure(
    sigmas: Sequence[float],
    sigma_max: float,
    path: str | Path,
    *,
    tolerance: float = 0.1,
    color: str = _C_ADAPT,
    edgecolor: str = "#8a3e0c",
) -> Path:
    """Histogram of the learned width, with the saturation band shaded.

    ch03:1613 requires this beside the saturation fraction. The fraction alone
    cannot distinguish a width piled entirely at the ceiling from one spread
    across the range with a tail reaching it, and those support different
    readings of every correlation computed over the width.
    """
    from .stats import saturation_fraction

    values = [s for s in sigmas if not math.isnan(s)]
    fraction = saturation_fraction(values, sigma_max, tolerance=tolerance)

    figure, axes = _figure()
    axes.hist(values, bins=40, color=color, edgecolor=edgecolor, linewidth=0.5)
    axes.axvspan(sigma_max - tolerance, sigma_max, color=_INK, alpha=0.12)
    axes.axvline(sigma_max, color=_INK, linewidth=1.2, linestyle="--",
                 label=f"batas atas = {sigma_max:g}")
    axes.set_xlabel(r"Lebar distribusi $\sigma_i$ (tahun)")
    axes.set_ylabel("Jumlah citra")
    axes.set_title(f"Fraksi saturasi = {_num(100.0 * fraction, 1)}%", fontsize=10)
    _comma_ticks(axes, "x")
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def distribution_examples_figure(
    centers: Sequence[float],
    curves: Sequence[tuple[str, Sequence[float], float, float]],
    path: str | Path,
) -> Path:
    """Predicted age distributions for a handful of cases, on one axis.

    ``curves`` holds ``(label, probabilities, actual age, predicted age)``. This is
    the figure the whole formulation argues for: chapter one's case is that one
    radiograph supports a range of ages rather than a number, and a wide curve for
    an older subject beside a narrow one for a child is that claim, shown.
    """
    figure, axes = _figure(6.8, 4.0)
    for index, (label, probabilities, actual, predicted) in enumerate(curves):
        axes.plot(
            centers,
            probabilities,
            color=_GREYS[index % len(_GREYS)],
            linewidth=1.4,
            label=f"{label}: usia {actual:.1f}, prediksi {predicted:.1f}",
        )
        axes.axvline(actual, color=_GREYS[index % len(_GREYS)], linewidth=0.8, linestyle=":")

    axes.set_xlim(*_age_limits(centers))
    axes.set_xlabel("Usia (tahun)")
    axes.set_ylabel("Probabilitas per bin")
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def calibration_figure(rows: Sequence[Any], path: str | Path) -> Path:
    """Reliability of the predicted spread: mean spread against realised RMSE.

    Exploratory and post-hoc, like everything else calibration-related here. The
    identity line is what calibration would look like; distance from it in a
    decile is how far off the width is at that level of predicted difficulty.
    """
    from .calibration import reliability_curve

    widths = [r.s for r in rows]
    errors = [abs(r.a_hat - r.a) for r in rows]
    bins = reliability_curve(widths, errors)
    if not bins:
        raise ValueError("this prediction table carries no predicted spread to calibrate")

    predicted = [b.mean_width for b in bins]
    realised = [b.realised_rmse for b in bins]
    limit = max(max(predicted), max(realised)) * 1.1

    figure, axes = _figure(4.8, 4.6)
    axes.plot([0, limit], [0, limit], color=_INK, linestyle="--", linewidth=1.0,
              label="terkalibrasi sempurna")
    axes.plot(predicted, realised, color=_GREYS[0], marker="o", markersize=5, linewidth=1.3,
              label="desil lebar prediksi")
    axes.set_xlabel(r"Rata-rata lebar prediksi $s$ (tahun)")
    axes.set_ylabel("RMSE teramati (tahun)")
    axes.set_xlim(0, limit)
    axes.set_ylim(0, limit)
    axes.set_aspect("equal", adjustable="box")
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def coverage_gap_figure(
    per_model: dict[str, Sequence[Any]],
    cfg: EvalConfig,
    path: str | Path,
    *,
    z: float = 1.96,
) -> Path:
    """Empirical coverage minus nominal, per age group, one line per cell.

    The reading M4 exists to move. An interval can sit at its nominal level
    overall while being far too wide for children and far too narrow for older
    adults, because those cancel; what matters is therefore the *spread* of this
    curve across the age groups rather than any single point on it. A flat line
    on zero is a width that means the same thing at every age.

    Exploratory and post-hoc, like everything else calibration-related here.
    """
    from .calibration import coverage_by_bucket

    models = list(per_model)
    if not models:
        raise ValueError("no cells carry a predicted spread to read coverage from")

    labels: list[str] = []
    figure, axes = _figure(TEXT_WIDTH_IN, 3.2)
    axes.axhline(0.0, color=_INK, linestyle="--", linewidth=1.0)

    for index, model in enumerate(models):
        rows = per_model[model]
        buckets = coverage_by_bucket(
            [r.a for r in rows],
            [r.s for r in rows],
            [abs(r.a_hat - r.a) for r in rows],
            cfg,
            z=z,
        )
        labels = [b["bucket"] for b in buckets]
        gaps = [
            b["empirical"] - b["nominal"] if b["n"] else math.nan for b in buckets
        ]
        axes.plot(
            range(len(labels)),
            gaps,
            marker="o",
            markersize=4,
            linewidth=1.3,
            label=run_title(model),
            color=_series_colour(index, len(models)),
        )

    axes.set_xticks(range(len(labels)))
    axes.set_xticklabels(labels)
    axes.set_xlabel("Kelompok usia (tahun)")
    axes.set_ylabel(f"Cakupan empiris $-$ nominal, $z={z:g}$")
    axes.grid(alpha=0.3, axis="y")
    axes.legend(
        frameon=False,
        fontsize=8,
        ncol=min(len(models), 3),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )
    return _save(figure, path)


# --------------------------------------------------------------------------
# The manifold band -- where the age axis came from
# --------------------------------------------------------------------------
#
# Everything else in this module reads a prediction table: what the estimator
# did. These five read the representation and the axis fitted from it: why the
# estimator was asked to do it that way. A calibration curve can say the warped
# grid helped; only these can say what the warp is.


def manifold_trajectory_figure(
    coords: Sequence[Sequence[float]],
    ages: Sequence[float],
    path: str | Path,
    *,
    trajectory: Sequence[Sequence[float]] = (),
    method: str = "t-SNE",
    subtitle: str = "",
) -> Path:
    """The pooled feature projected to two dimensions, with the fitted path on it.

    The picture the whole warp argument rests on. Points are radiographs coloured
    by chronological age; the line is the sequence of age-slice medoids the arc
    length was measured along, in age order. If the claim is right the line is a
    path rather than a tangle, and its steps crowd together at the old end --
    the same distance in years buying less and less movement through the space.

    What it is not: the axes are neither labelled nor ticked, because neither
    projection coordinate is a quantity and t-SNE distances are not distances.
    The measurement is `arc_length_figure`; this is what it was measured on.
    """
    if len(coords) != len(ages):
        raise ValueError(f"{len(coords)} points against {len(ages)} ages")
    if not len(coords):
        raise ValueError("the trajectory figure needs at least one point")

    size, alpha = _projection_marker(len(coords))
    figure, axes = _figure(5.4, 4.6 if subtitle else 4.4)
    scatter = axes.scatter(
        [c[0] for c in coords],
        [c[1] for c in coords],
        c=list(ages),
        cmap=_projection_cmap("viridis"),
        s=size,
        alpha=alpha,
        linewidths=0,
    )

    if len(trajectory):
        xs = [point[0] for point in trajectory]
        ys = [point[1] for point in trajectory]
        axes.plot(xs, ys, color=_INK, linewidth=1.4, alpha=0.9, zorder=3)
        axes.scatter(xs, ys, facecolor="white", edgecolor=_INK, s=26, linewidths=1.1, zorder=4)
        axes.scatter(
            xs[:1], ys[:1], facecolor=_INK, edgecolor=_INK, s=34, zorder=5, label="termuda"
        )
        axes.legend(frameon=False, fontsize=8, loc="best")

    _projection_axes(axes, method)
    _projection_colorbar(figure, axes, scatter, "Usia kronologis (tahun)")
    if subtitle:
        axes.set_title(subtitle, fontsize=8, color=_GREYS[1])
    return _save(figure, path)


def arc_length_figure(
    anchor_ages: Sequence[float],
    arc_lengths: Sequence[float],
    path: str | Path,
    *,
    label: str = "",
) -> Path:
    """Cumulative distance through the feature space against chronological age.

    The measurement, before any rescaling. A straight line would mean a year is a
    year everywhere on the axis and the warp is the identity. The hypothesis is a
    curve that rises steeply while the roots are still closing and flattens after,
    because what remains is degenerative and moves the representation very little.

    The dashed line is what a constant rate would have looked like, drawn through
    the two endpoints so that the departure from it is the reading.
    """
    if len(anchor_ages) != len(arc_lengths) or len(anchor_ages) < 2:
        raise ValueError("need at least two matched (age, arc length) anchors")

    ages = list(anchor_ages)
    lengths = list(arc_lengths)

    figure, axes = _figure(5.0, 3.4)
    axes.plot(
        [ages[0], ages[-1]],
        [lengths[0], lengths[-1]],
        color=_INK,
        linestyle="--",
        linewidth=1.0,
        label="laju tetap",
    )
    axes.plot(
        ages,
        lengths,
        color=_GREYS[0],
        marker="o",
        markersize=4,
        linewidth=1.4,
        label=label or "panjang busur terukur",
    )
    axes.set_xlabel("Usia kronologis (tahun)")
    axes.set_ylabel("Panjang busur kumulatif")
    axes.grid(alpha=0.3)
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def warp_rate_figure(
    series: dict[str, Sequence[float]],
    path: str | Path,
    *,
    age_min: float = 0.0,
    age_max: float = 100.0,
) -> Path:
    """``dphi/da``: how much warped axis one year of age buys, against age.

    The compression claim reduced to one curve. Above one, a year of age moves
    the axis further than average; below one, less. The registered expectation is
    a curve that starts high and falls -- which is the same statement as "a width
    constant in years is a different amount of smoothing at each end".

    Several series on one axes on purpose: under Protocol B there are five fitted
    axes and their agreement bounds every reading taken from them, so they are
    drawn together rather than one per page.
    """
    import numpy as np

    if not series:
        raise ValueError("no fitted axis to draw")

    figure, axes = _figure(TEXT_WIDTH_IN, 3.2)
    axes.axhline(1.0, color=_INK, linestyle="--", linewidth=1.0)

    for index, (label, knots) in enumerate(series.items()):
        values = np.asarray(list(knots), dtype=float)
        grid = np.linspace(age_min, age_max, len(values))
        axes.plot(
            grid,
            np.gradient(values, grid),
            color=_series_colour(index, len(series)),
            linewidth=1.3,
            label=label,
        )

    axes.set_xlabel("Usia kronologis (tahun)")
    axes.set_ylabel(r"$d\varphi/da$")
    axes.grid(alpha=0.3)
    axes.legend(
        frameon=False,
        fontsize=8,
        ncol=min(len(series), 3),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )
    return _save(figure, path)


def grid_density_figure(
    series: dict[str, Sequence[float]],
    path: str | Path,
) -> Path:
    """Bins per year of age, against age. What the warp does to the grid.

    The consequence of the curve above, in the units the model actually works in.
    A uniform grid is a flat line; a warped one spends its resolution where the
    evidence changes fastest and thins out where it does not. The `60+` end is
    where the two differ most and where Chapter IV puts the largest errors.
    """
    if not series:
        raise ValueError("no grid to draw")

    figure, axes = _figure(TEXT_WIDTH_IN, 3.0)
    for index, (label, centers) in enumerate(series.items()):
        points = list(centers)
        if len(points) < 2:
            raise ValueError(f"{label}: a grid needs at least two centres")
        midpoints = [(a + b) / 2 for a, b in zip(points, points[1:], strict=False)]
        density = [1.0 / (b - a) for a, b in zip(points, points[1:], strict=False)]
        axes.plot(
            midpoints,
            density,
            color=_series_colour(index, len(series)),
            linewidth=1.3,
            label=label,
        )

    axes.set_xlabel("Usia kronologis (tahun)")
    axes.set_ylabel("Bin per tahun")
    axes.grid(alpha=0.3)
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def warped_target_figure(
    centers: Sequence[float],
    warped_grid: Sequence[float],
    knots: Sequence[float],
    ages: Sequence[float],
    path: str | Path,
    *,
    sigma: float = 2.0,
    age_min: float = 0.0,
    age_max: float = 100.0,
) -> Path:
    """The training target at several ages, drawn in years.

    The mechanism, and the figure that explains the method rather than measuring
    it. One width in the warped coordinate is not one width in years: the same
    sigma produces a narrow target where phi climbs steeply and a wide one where
    it has flattened. That widening is not a model output and costs no parameter
    -- it falls out of the axis -- which is the difference between this and the
    learned width Chapter IV found tracking chronological age.

    Drawn against uniform-grid targets at the same ages, dashed, so the two are
    read as one picture.
    """
    import numpy as np

    from ..config.schema import warp_forward

    years = np.asarray(list(centers), dtype=float)
    warped = np.asarray(list(warped_grid), dtype=float)
    knot_values = tuple(float(k) for k in knots)

    figure, axes = _figure(TEXT_WIDTH_IN, 3.2)
    for index, age in enumerate(ages):
        colour = _series_colour(index, len(ages))

        # Warped: the Gaussian lives on the uniform warped grid, and is read back
        # against the years those bins actually stand for.
        centre = warp_forward(float(age), knot_values, age_min, age_max)
        weights = np.exp(-((warped - centre) ** 2) / (2.0 * sigma**2))
        weights = weights / max(weights.sum(), 1e-12)
        axes.plot(years, weights, color=colour, linewidth=1.4, label=f"{age:g} th")

        # Uniform: the same sigma, in years, on the unwarped grid.
        plain = np.linspace(age_min, age_max, len(years))
        flat = np.exp(-((plain - float(age)) ** 2) / (2.0 * sigma**2))
        flat = flat / max(flat.sum(), 1e-12)
        axes.plot(plain, flat, color=colour, linewidth=1.0, linestyle="--", alpha=0.7)

    axes.set_xlabel("Usia (tahun)")
    axes.set_ylabel("Massa target per bin")
    axes.set_xlim(age_min, age_max)
    axes.grid(alpha=0.3)
    axes.legend(
        frameon=False,
        fontsize=8,
        title="terwarp (garis penuh) vs seragam (putus-putus)",
        title_fontsize=8,
        ncol=min(len(ages), 4),
        loc="upper right",
    )
    return _save(figure, path)


# --------------------------------------------------------------------------
# Method schematic
# --------------------------------------------------------------------------


def architecture_figure(path: str | Path, *, num_bins: int = 201) -> Path:
    """The three scenarios as one forward pass with a different head.

    Drawn rather than drafted by hand, for the same reason the tables are
    generated: a schematic maintained separately from the code drifts from it,
    and a reader cannot tell. The layout mirrors ``AgeModel.forward`` -- backbone,
    pooled feature, head, and an optional width branch -- so a head added to the
    registry is a box added here and nowhere else.

    The lower axes carry the target construction, which is the part of the method
    no architecture diagram usually shows and the part this thesis is about: the
    label is a distribution over bin centres, not a number.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.4, 5.2), gridspec_kw={"height_ratios": [3.0, 2.0]}
    )

    def box(axes: Any, x: float, y: float, w: float, h: float, text: str, *, tone: int = 2) -> None:
        from matplotlib.patches import FancyBboxPatch

        axes.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor=_GREYS[tone],
                edgecolor="black",
                linewidth=0.8,
            )
        )
        axes.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)

    def arrow(axes: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
        axes.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 0.9},
        )

    for axes in (top, bottom):
        axes.set_xlim(0, 1)
        axes.set_ylim(0, 1)
        axes.axis("off")

    # Forward path, shared by every scenario.
    box(top, 0.01, 0.40, 0.13, 0.22, "Radiograf\npanoramik\n$3\\times384\\times768$", tone=3)
    arrow(top, (0.14, 0.51), (0.18, 0.51))
    box(top, 0.18, 0.40, 0.14, 0.22, "Backbone\nResNeXt-50\n(pralatih)", tone=1)
    arrow(top, (0.32, 0.51), (0.36, 0.51))
    box(top, 0.36, 0.40, 0.11, 0.22, "GAP\n$z \\in \\mathbb{R}^{d}$", tone=2)

    # Three branches. The scenario labels are the thesis's own S1/S2/S3.
    branches = [
        (
            0.80,
            "Kepala skalar\n(1 keluaran)",
            "$\\hat a$ terbatas\nS1",
            4,
        ),
        (
            0.46,
            f"Kepala distribusi\n$K = {num_bins}$ bin",
            "$p_i$,  $\\hat a = \\sum_k a_k p_{ik}$\nsebaran $s_i$\nS2, S3",
            1,
        ),
        (
            0.10,
            "Cabang $\\sigma$\n(hanya adaptif)",
            "$\\sigma_i$ per citra\nS3",
            3,
        ),
    ]
    for y, head_text, out_text, tone in branches:
        arrow(top, (0.47, 0.51), (0.53, y + 0.09))
        box(top, 0.53, y, 0.17, 0.18, head_text, tone=tone)
        arrow(top, (0.70, y + 0.09), (0.75, y + 0.09))
        box(top, 0.75, y, 0.24, 0.18, out_text, tone=2)

    top.text(0.0, 0.98, "Jalur maju", fontsize=8, fontweight="bold", va="top")

    # Target construction: the label is a distribution, which is the claim.
    box(bottom, 0.01, 0.36, 0.15, 0.30, "Usia\nkronologis $a_i$", tone=3)
    arrow(bottom, (0.16, 0.51), (0.21, 0.51))
    box(
        bottom,
        0.21,
        0.36,
        0.24,
        0.30,
        "$q_{ik} \\propto \\exp\\!\\left(-\\dfrac{(a_k - a_i)^2}{2\\sigma_i^2}\\right)$\n"
        "pada pusat bin $a_k$",
        tone=2,
    )
    arrow(bottom, (0.45, 0.51), (0.50, 0.51))
    box(bottom, 0.50, 0.36, 0.20, 0.30, "Target\ndistribusi $q_i$", tone=1)
    arrow(bottom, (0.70, 0.51), (0.75, 0.51))
    box(
        bottom,
        0.75,
        0.36,
        0.24,
        0.30,
        "$\\mathcal{L} = \\mathrm{KL}(q_i \\,\\|\\, p_i)$\n$+\\ \\lambda\\,|\\hat a - a_i|$",
        tone=2,
    )

    # Where sigma enters, and it is the whole difference between S2 and S3.
    bottom.annotate(
        "$\\sigma_i$ tetap (S2) atau diprediksi cabang $\\sigma$ (S3)",
        xy=(0.33, 0.36),
        xytext=(0.33, 0.12),
        ha="center",
        fontsize=7.5,
        arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 0.8},
    )
    bottom.text(0.0, 0.98, "Pembentukan target", fontsize=8, fontweight="bold", va="top")

    return _save(figure, path)


def preprocessing_panel_figure(
    stages: Sequence[tuple[str, Any]], path: str | Path
) -> Path:
    """One specimen through the offline pipeline, one panel per stage.

    ``stages`` holds ``(label, image array)`` in pipeline order. The panel exists
    because CLAHE is applied once, offline, and never appears in a training log:
    a reader has no other way to see what the network was actually shown, and the
    photometric augmentations are pinned off precisely because this step already
    normalised contrast.
    """
    if not stages:
        raise ValueError("the preprocessing panel needs at least one stage")

    figure, axes = _grid(1, len(stages), 2.3 * len(stages), 2.6)
    for column, (label, image) in enumerate(stages):
        panel = axes[0][column]
        panel.imshow(image, cmap="gray", aspect="equal")
        panel.set_title(label, fontsize=8)
        panel.set_xticks([])
        panel.set_yticks([])
    return _save(figure, path)


# --------------------------------------------------------------------------
# Main results, across cells
# --------------------------------------------------------------------------


def forest_figure(
    entries: Sequence[tuple[str, float, float, float, int]],
    path: str | Path,
    *,
    xlabel: str = "MAE (tahun)",
    reference: float | None = None,
) -> Path:
    """Point estimate and interval per cell, one row each.

    The figure the main claim rests on. A table of MAE with intervals in
    parentheses makes a reader compute overlap in their head; drawn, the overlap
    is the finding. Rows keep the order they are passed in, so the caller decides
    the reading order rather than the alphabet.
    """
    if not entries:
        raise ValueError("the forest figure needs at least one cell")

    from matplotlib.transforms import blended_transform_factory

    labels = [e[0] for e in entries]
    estimates = [e[1] for e in entries]
    lows = [e[1] - e[2] for e in entries]
    highs = [e[3] - e[1] for e in entries]
    positions = list(range(len(entries) - 1, -1, -1))

    figure, axes = _figure(6.4, 0.42 * len(entries) + 1.6)
    if reference is not None:
        axes.axvline(reference, color=_INK, linewidth=0.8, linestyle=":", alpha=0.7)

    axes.errorbar(
        estimates,
        positions,
        xerr=[lows, highs],
        fmt="o",
        markersize=5,
        color=_GREYS[0],
        ecolor=_GREYS[0],
        elinewidth=1.2,
        capsize=3,
    )

    # The numeric column sits outside the axes, aligned, rather than trailing
    # each interval: a value printed at the end of its own whisker lands at a
    # different x on every row and the column stops being readable as a column.
    outside = blended_transform_factory(axes.transAxes, axes.transData)
    for (_label, estimate, low, high, n), y in zip(entries, positions, strict=True):
        axes.text(
            1.03,
            y,
            f"{_num(estimate, 3)} [{_num(low, 3)}, {_num(high, 3)}]   n = {n}",
            transform=outside,
            va="center",
            fontsize=7.5,
        )

    axes.set_yticks(positions, labels, fontsize=8)
    axes.set_xlabel(xlabel)
    axes.margins(x=0.05)
    axes.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5)
    axes.set_axisbelow(True)
    return _save(figure, path)


def seed_variance_figure(
    groups: Sequence[tuple[str, Sequence[tuple[int | None, float]]]],
    path: str | Path,
    *,
    mde_years: float | None = None,
) -> Path:
    """Every training of one configuration, as a point; the spread is the finding.

    ch03:1413 fixes the detectability threshold from sampling variation in the
    *test set* and says nothing about variation between two trainings of the same
    configuration. Every "does not shift performance" reading in chapter four is
    a statement that a difference is smaller than noise, and this is the figure
    that shows what noise was. The threshold band is drawn around each group's
    own mean so the two quantities can be compared by eye rather than by
    arithmetic.
    """
    if not groups:
        raise ValueError("the seed-variance figure needs at least one group")

    from matplotlib.patches import Rectangle

    figure, axes = _figure(min(TEXT_WIDTH_IN, 1.4 * len(groups) + 1.6), 3.0)
    seed_positions: list[float] = []
    seed_labels: list[str] = []
    for index, (_label, members) in enumerate(groups):
        values = [mae for _, mae in members]
        centre = _mean(values)
        if mde_years is not None:
            axes.add_patch(
                Rectangle(
                    (index - 0.34, centre - mde_years),
                    0.68,
                    2 * mde_years,
                    facecolor=_GREYS[2],
                    edgecolor="none",
                    alpha=0.40,
                    zorder=0,
                )
            )
        axes.hlines(centre, index - 0.34, index + 0.34, color=_INK, linewidth=1.3, zorder=3)
        # Every training of one configuration used to be drawn on one x, with
        # its seed written beside it: three points at the same x produce three
        # labels on top of one another, and the spread this figure exists to
        # show disappears behind them. Spread the members out and put the seed
        # on the axis, where a label cannot land on a point.
        span = 0.44
        offsets = (
            [0.0] if len(members) == 1
            else [(-span / 2) + span * i / (len(members) - 1) for i in range(len(members))]
        )
        for offset, (seed, mae) in zip(offsets, members, strict=True):
            axes.plot(index + offset, mae, marker="o", markersize=4.5, color=_INK, zorder=4)
            seed_positions.append(index + offset)
            seed_labels.append("n/a" if seed is None else str(seed))
        if len(values) > 1:
            axes.annotate(
                f"rentang {_num(max(values) - min(values), 4)} tahun",
                xy=(index, max(values)),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=_GREYS[1],
            )

    from matplotlib.transforms import blended_transform_factory

    under = blended_transform_factory(axes.transData, axes.transAxes)
    for position, label in zip(seed_positions, seed_labels, strict=True):
        axes.text(position, -0.03, label, transform=under, ha="center", va="top",
                  fontsize=6.5, color=_GREYS[1])
    axes.set_xticks(range(len(groups)), [label for label, _ in groups], fontsize=7.5)
    axes.tick_params(axis="x", which="major", length=0, pad=16)
    axes.set_ylabel("MAE (tahun)")
    _comma_ticks(axes)
    axes.margins(x=0.12, y=0.22)
    if mde_years is not None:
        axes.set_title(
            f"Pita abu-abu: ambang keterdeteksian ±{_num(mde_years, 2)} tahun",
            fontsize=8.5,
        )
    return _save(figure, path)


def ablation_panel_figure(
    panels: Sequence[tuple[str, str, bool, Sequence[tuple[str, float | None, float, float, float, bool]]]],
    path: str | Path,
    *,
    ylabel: str = "MAE (tahun)",
) -> Path:
    """One panel per ablated factor, arms on the factor's own axis.

    ``panels`` holds ``(title, x label, numeric?, arms)`` where each arm is
    ``(label, level, mae, low, high, is_reference)``.

    Every arm carries its interval, and the reference arm is drawn open rather
    than filled. Both are load-bearing: an ablation group is registered
    descriptive-only, so the figure must not invite a reader to rank arms whose
    intervals overlap, and the reference has to be visible *on the axis* for a
    concave hypothesis such as A1's to be readable at all.
    """
    if not panels:
        raise ValueError("the ablation panel needs at least one factor")

    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    # One y axis across every panel. Each factor on its own scale turns a
    # hundredth of a year into a cliff, and the registered reading of these
    # groups is that the arms are close -- which is only visible on a shared
    # axis. The unit is the same in every panel, so sharing costs nothing.
    figure, axes = _grid(rows, columns, 1.95 * columns, 1.85 * rows, sharey=True)

    for index, (title, xlabel, numeric, arms) in enumerate(panels):
        panel = axes[index // columns][index % columns]
        levels = [a[1] for a in arms]
        values = [a[2] for a in arms]
        lows = [a[2] - a[3] for a in arms]
        highs = [a[4] - a[2] for a in arms]

        if numeric and all(level is not None for level in levels):
            panel.errorbar(
                levels,
                values,
                yerr=[lows, highs],
                fmt="-",
                color=_INK,
                ecolor=_GREYS[1],
                elinewidth=0.9,
                capsize=2,
                capthick=0.7,
                linewidth=1.0,
                zorder=2,
            )
            for _label, level, value, _, _, is_reference in arms:
                panel.plot(
                    level,
                    value,
                    marker="o",
                    markersize=5,
                    markerfacecolor="white" if is_reference else _INK,
                    markeredgecolor=_ACCENT if is_reference else _INK,
                    markeredgewidth=1.2 if is_reference else 0.6,
                    zorder=3,
                )
            panel.set_xlabel(xlabel, fontsize=8)
        else:
            # A dot and whisker rather than a bar, even though the factor is
            # categorical. A bar has to start at zero to be honest, the y axis
            # is shared across the panels, and an axis stretched from zero to
            # 2.6 years leaves every interval in every panel a few pixels tall
            # -- which is the one thing these panels have to show.
            positions = list(range(len(arms)))
            panel.errorbar(
                positions,
                values,
                yerr=[lows, highs],
                fmt="none",
                ecolor=_GREYS[1],
                elinewidth=0.9,
                capsize=2,
                capthick=0.7,
                zorder=2,
            )
            for position, (_label, _level, value, _low, _high, is_reference) in zip(
                positions, arms, strict=True
            ):
                panel.plot(
                    position,
                    value,
                    marker="o",
                    markersize=5,
                    markerfacecolor="white" if is_reference else _INK,
                    markeredgecolor=_ACCENT if is_reference else _INK,
                    markeredgewidth=1.2 if is_reference else 0.6,
                    zorder=3,
                )
            panel.set_xticks(positions, [a[0] for a in arms], fontsize=7.5)
            panel.set_xlim(-0.5, len(arms) - 0.5)
            panel.set_xlabel(xlabel, fontsize=8)

        reference = next((a[2] for a in arms if a[5]), None)
        if reference is not None:
            panel.axhline(reference, color=_ACCENT, linewidth=0.7, linestyle=(0, (4, 3)), alpha=0.9)

        panel.set_title(title, fontsize=8.5)
        # Only the leftmost panel of a row carries the unit: the axis is shared,
        # and repeating the label three times across a row is three times the ink
        # for the same sentence.
        if index % columns == 0:
            panel.set_ylabel(ylabel, fontsize=8)
        panel.tick_params(labelsize=7.5)
        _comma_ticks(panel)

    for empty in range(len(panels), rows * columns):
        axes[empty // columns][empty % columns].axis("off")

    return _save(figure, path)


def cumulative_error_figure(
    per_model: dict[str, Sequence[Any]],
    path: str | Path,
    *,
    max_tolerance: float = 10.0,
    marks: Sequence[float] = (1.0, 5.0),
) -> Path:
    """Fraction of cases within a tolerance, as the tolerance sweeps.

    The tolerance table reports this at five fixed points, and the choice of
    those points is doing work the reader cannot see: two models can agree at
    1 and 5 years and differ everywhere between. The curve is the whole function,
    and it is the form a forensic reader wants -- an age estimate is used at a
    tolerance the case decides, not at the one the thesis tabulated.
    """
    if not per_model:
        raise ValueError("the cumulative-error figure needs at least one cell")

    steps = 200
    grid = [max_tolerance * i / steps for i in range(steps + 1)]

    figure, axes = _figure(6.0, 4.0)
    for index, (name, rows) in enumerate(per_model.items()):
        errors = sorted(abs(r.a_hat - r.a) for r in rows)
        n = len(errors)
        fractions = []
        position = 0
        for tolerance in grid:
            while position < n and errors[position] <= tolerance:
                position += 1
            fractions.append(position / n)
        axes.plot(
            grid,
            fractions,
            color=_GREYS[index % len(_GREYS)],
            linewidth=1.4,
            linestyle=["-", "--", ":", "-."][index % 4],
            label=run_title(name),
        )

    for mark in marks:
        axes.axvline(mark, color=_INK, linewidth=0.7, linestyle=":", alpha=0.5)

    axes.set_xlabel("Toleransi $t$ (tahun)")
    axes.set_ylabel("Fraksi kasus dengan $|e| \\leq t$")
    axes.set_xlim(0, max_tolerance)
    axes.set_ylim(0, 1.0)
    axes.legend(frameon=False, fontsize=8, loc="lower right")
    axes.grid(linestyle=":", linewidth=0.5, alpha=0.5)
    axes.set_axisbelow(True)
    return _save(figure, path)


# --------------------------------------------------------------------------
# The width, and whether it means anything
# --------------------------------------------------------------------------


def sigma_error_figure(
    rows: Sequence[Any],
    path: str | Path,
    *,
    column: str = "sigma",
    bins: int = 10,
) -> Path:
    """The predicted width against the error it is supposed to anticipate.

    The registered uncertainty claim (ch03:1502-1534) is a correlation, and a
    correlation is a number that a cloud can contradict. Both coefficients are
    annotated, and so is the age-controlled partial -- the primary reading, since
    width and error both track age and a raw association proves little on its
    own. Binned means are drawn over the cloud because 500 points at one width
    hide their own trend.
    """
    from .stats import correlation_pair, partial_correlation

    pairs = [
        (getattr(r, column), abs(r.a_hat - r.a), r.a)
        for r in rows
        if getattr(r, column) == getattr(r, column)
    ]
    if not pairs:
        raise ValueError(f"this prediction table carries no {column!r} to plot")

    widths = [p[0] for p in pairs]
    errors = [p[1] for p in pairs]
    ages = [p[2] for p in pairs]

    coefficients = correlation_pair(widths, errors)
    controlled = partial_correlation(widths, errors, ages, method="spearman")

    figure, axes = _figure(5.6, 4.2)
    axes.scatter(widths, errors, s=8, alpha=0.35, color=_GREYS[0], edgecolors="none")

    ordered = sorted(pairs)
    per_bin = max(1, len(ordered) // bins)
    centres, means = [], []
    for start in range(0, len(ordered), per_bin):
        chunk = ordered[start : start + per_bin]
        if len(chunk) < max(2, per_bin // 2):
            continue
        centres.append(_mean([c[0] for c in chunk]))
        means.append(_mean([c[1] for c in chunk]))
    axes.plot(centres, means, color=_INK, marker="o", markersize=4, linewidth=1.3,
              label="rata-rata per desil lebar")

    label = r"$\sigma_i$" if column == "sigma" else "$s_i$"
    axes.set_xlabel(f"Lebar prediksi {label} (tahun)")
    axes.set_ylabel("Kesalahan mutlak $|e_i|$ (tahun)")
    axes.set_title(
        f"Pearson {coefficients.pearson:.3f}, Spearman {coefficients.spearman:.3f}; "
        f"parsial terkendali usia {controlled:.3f}",
        fontsize=8.5,
    )
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def risk_coverage_figure(
    per_model: dict[str, Sequence[Any]],
    path: str | Path,
    *,
    max_rejected: float = 0.5,
    column: str = "s",
) -> Path:
    """Error over the cases kept, as the widest predictions are set aside.

    Calibration says the width is honest about its own scale; this says whether
    it is usable. A model whose width ranks cases by difficulty lets a reader
    defer the hardest fraction and keep a lower error on the rest, which is the
    form a forensic workflow would actually take. A flat curve means the width
    orders nothing, however well calibrated it is -- ordering and calibration are
    separate claims, and only this figure speaks to the first in operational
    terms.
    """
    usable = {
        name: sorted(
            (
                (getattr(r, column), abs(r.a_hat - r.a))
                for r in rows
                if getattr(r, column) == getattr(r, column)
            ),
            reverse=True,
        )
        for name, rows in per_model.items()
    }
    usable = {name: pairs for name, pairs in usable.items() if pairs}
    if not usable:
        raise ValueError(f"no cell in this set carries a {column!r} column to rank by")

    figure, axes = _figure(6.0, 4.0)
    for index, (name, pairs) in enumerate(usable.items()):
        n = len(pairs)
        coverage, mae = [], []
        for rejected in range(int(n * max_rejected) + 1):
            kept = pairs[rejected:]
            coverage.append(len(kept) / n)
            mae.append(_mean([e for _, e in kept]))
        axes.plot(
            coverage,
            mae,
            color=_GREYS[index % len(_GREYS)],
            linestyle=["-", "--", ":", "-."][index % 4],
            linewidth=1.4,
            label=run_title(name),
        )

    axes.set_xlabel("Cakupan: fraksi kasus yang dipertahankan")
    axes.set_ylabel("MAE pada kasus yang dipertahankan (tahun)")
    axes.invert_xaxis()
    axes.legend(frameon=False, fontsize=8)
    axes.grid(linestyle=":", linewidth=0.5, alpha=0.5)
    axes.set_axisbelow(True)
    return _save(figure, path)


def sigma_by_group_figure(
    rows: Sequence[Any],
    path: str | Path,
    cfg: EvalConfig,
    *,
    by: str = "age",
    column: str = "sigma",
    sigma_max: float | None = None,
) -> Path:
    """The width per age decade, or per recorded sex, as a box each.

    The histogram answers how much of the width piled against its ceiling; this
    answers where. A width that saturates only for the oldest group is a
    different object from one that saturates everywhere, and the two support
    different readings of every correlation computed over it.
    """
    from .metrics import bucket_label, in_bucket

    values = [(r, getattr(r, column)) for r in rows if getattr(r, column) == getattr(r, column)]
    if not values:
        raise ValueError(f"this prediction table carries no {column!r} to group")

    if by == "sex":
        groups: dict[str, list[float]] = {}
        for row, width in values:
            groups.setdefault(row.sex or "unknown", []).append(width)
        labels = sorted(groups)
        xlabel = "Jenis kelamin"
    else:
        groups = {}
        for low, high in cfg.buckets:
            label = bucket_label(low, high)
            chunk = [w for row, w in values if in_bucket(row.a, low, high)]
            if chunk:
                groups[label] = chunk
        labels = list(groups)
        xlabel = "Kelompok usia (tahun)"

    figure, axes = _figure(max(4.6, 1.1 * len(labels) + 2.4), 3.8)
    axes.boxplot(
        [groups[label] for label in labels],
        tick_labels=labels,
        showmeans=True,
        widths=0.55,
        patch_artist=True,
        boxprops={"facecolor": _GREYS[2], "edgecolor": "black"},
        medianprops={"color": "black", "linewidth": 1.3},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.4},
    )
    if sigma_max is not None:
        axes.axhline(sigma_max, color=_INK, linewidth=1.0, linestyle="--",
                     label=f"batas atas = {sigma_max:g}")
        axes.legend(frameon=False, fontsize=8)

    for index, label in enumerate(labels, start=1):
        axes.annotate(
            f"n={len(groups[label])}",
            xy=(index, min(groups[label])),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )

    axes.set_xlabel(xlabel)
    axes.set_ylabel(
        r"Lebar $\sigma_i$ (tahun)" if column == "sigma" else "Sebaran $s_i$ (tahun)"
    )
    axes.margins(y=0.16)
    return _save(figure, path)


def saturation_curve_figure(
    points: Sequence[tuple[str, float, float]], path: str | Path
) -> Path:
    """Saturation fraction against the upper bound the arm was given.

    ``points`` holds ``(label, sigma_max, fraction)``. A single arm's saturation
    fraction is compatible with two stories -- a width that wants to be large, or
    a regulariser too weak to hold it anywhere -- and only moving the ceiling
    separates them. A fraction that stays high as the ceiling rises is the second
    (ch03:1138-1174).
    """
    if not points:
        raise ValueError("the saturation curve needs at least one arm")

    ordered = sorted(points, key=lambda p: p[1])
    bounds = [p[1] for p in ordered]
    fractions = [p[2] for p in ordered]

    figure, axes = _figure(5.2, 3.8)
    axes.plot(bounds, fractions, color=_GREYS[0], marker="o", markersize=6, linewidth=1.3)
    for label, bound, fraction in ordered:
        axes.annotate(
            f"{label}\n{fraction:.1%}",
            xy=(bound, fraction),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
        )
    axes.set_xlabel(r"Batas atas $\sigma_{\mathrm{maks}}$ (tahun)")
    axes.set_ylabel("Fraksi saturasi")
    axes.set_ylim(0.0, 1.08)
    axes.margins(x=0.20)
    axes.grid(linestyle=":", linewidth=0.5, alpha=0.5)
    axes.set_axisbelow(True)
    return _save(figure, path)


# --------------------------------------------------------------------------
# Agreement, subgroups, protocol
# --------------------------------------------------------------------------


def bland_altman_figure(rows: Sequence[Any], path: str | Path, *, title: str = "") -> Path:
    """Difference against mean, with the bias and its limits of agreement.

    The scatter against the identity line answers whether predictions land on the
    truth. This answers the question a forensic reader asks next and separately:
    across what interval a single estimate may be wrong. The limits are the
    quantity a report would have to quote, and they are wider than any MAE
    suggests.
    """
    means = [(r.a + r.a_hat) / 2.0 for r in rows]
    differences = [r.a_hat - r.a for r in rows]
    bias = _mean(differences)
    variance = (
        sum((d - bias) ** 2 for d in differences) / (len(differences) - 1)
        if len(differences) > 1
        else 0.0
    )
    deviation = math.sqrt(variance)
    upper, lower = bias + 1.96 * deviation, bias - 1.96 * deviation

    figure, axes = _figure(5.8, 4.2)
    axes.scatter(means, differences, s=8, alpha=0.4, color=_GREYS[0], edgecolors="none")
    for value, style, label in (
        (bias, "-", f"bias = {bias:+.3f}"),
        (upper, "--", f"+1,96 SD = {upper:+.3f}"),
        (lower, "--", f"-1,96 SD = {lower:+.3f}"),
    ):
        axes.axhline(value, color=_INK, linewidth=1.0, linestyle=style)
        axes.annotate(
            label,
            xy=(max(means), value),
            xytext=(-2, 4),
            textcoords="offset points",
            ha="right",
            fontsize=7.5,
        )

    axes.set_xlabel("Rata-rata usia sebenarnya dan prediksi (tahun)")
    axes.set_ylabel("Prediksi $-$ sebenarnya (tahun)")
    if title:
        axes.set_title(title, fontsize=10)
    return _save(figure, path)


def paired_delta_figure(
    test_errors: Sequence[float],
    baseline_errors: Sequence[float],
    path: str | Path,
    cfg: EvalConfig,
    *,
    test_label: str = "uji",
    baseline_label: str = "acuan",
) -> Path:
    """Per-image change in absolute error, and the interval on its mean.

    A difference in MAE is one number standing for thousands of per-image
    changes, and those changes have a shape: a mean shift of a tenth of a year
    can be a small move on every image or a large move on a few. The interval
    drawn over the histogram is the paired bootstrap the report quotes, computed
    from the same aligned errors, so the figure and the sentence cannot disagree.
    No verdict is drawn here; that stays with the two pre-registered comparisons.
    """
    from .stats import paired_bootstrap

    deltas = [t - b for t, b in zip(test_errors, baseline_errors, strict=True)]
    interval = paired_bootstrap(
        test_errors,
        baseline_errors,
        n_resamples=cfg.bootstrap_n,
        level=cfg.ci_level,
        seed=cfg.bootstrap_seed,
    )

    figure, axes = _figure(6.0, 3.8)
    axes.hist(deltas, bins=50, color=_GREYS[1], edgecolor=_GREYS[0], linewidth=0.5)
    axes.axvline(0.0, color=_INK, linewidth=1.0, linestyle="--")
    axes.axvline(interval.estimate, color=_INK, linewidth=1.4,
                 label=f"$\\Delta$MAE = {interval.estimate:+.4f}")
    axes.axvspan(interval.low, interval.high, color=_INK, alpha=0.12,
                 label=f"{cfg.ci_level:.0%} CI [{interval.low:+.4f}, {interval.high:+.4f}]")

    axes.set_xlabel(f"$|e|$ {test_label} $-$ $|e|$ {baseline_label} per citra (tahun)")
    axes.set_ylabel("Jumlah citra")
    axes.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def fold_mae_figure(
    groups: Sequence[tuple[str, Sequence[tuple[int, float]], float | None]],
    path: str | Path,
) -> Path:
    """Per-fold MAE as points, with the pooled out-of-fold value as a line.

    ``groups`` holds ``(label, [(fold, mae)], pooled MAE or None)``. Fold spread
    and seed spread are different quantities and neither substitutes for the
    other: this one is sampling variation across five held-out partitions of the
    same population, which is exactly what Protocol B was adopted to average
    over (ch03:1571-1578). Drawing the pooled value across the points shows what
    the concatenation bought.
    """
    if not groups:
        raise ValueError("the fold figure needs at least one model")

    figure, axes = _figure(min(TEXT_WIDTH_IN, 1.4 * len(groups) + 1.6), 3.0)
    fold_positions: list[float] = []
    fold_labels: list[str] = []
    for index, (_label, folds, pooled) in enumerate(groups):
        span = 0.5
        ordered = sorted(folds)
        offsets = (
            [0.0] if len(ordered) == 1
            else [(-span / 2) + span * i / (len(ordered) - 1) for i in range(len(ordered))]
        )
        for offset, (fold, mae) in zip(offsets, ordered, strict=True):
            axes.plot(index + offset, mae, marker="o", markersize=4, color=_INK, zorder=3)
            fold_positions.append(index + offset)
            fold_labels.append(str(fold))
        if pooled is not None:
            axes.hlines(pooled, index - 0.38, index + 0.38, color=_ACCENT, linewidth=1.4,
                        zorder=4)
            axes.annotate(
                _num(pooled, 3),
                xy=(index + 0.38, pooled),
                xytext=(2, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=6.5,
                color=_ACCENT,
            )

    from matplotlib.transforms import blended_transform_factory

    under = blended_transform_factory(axes.transData, axes.transAxes)
    for position, label in zip(fold_positions, fold_labels, strict=True):
        axes.text(position, -0.03, label, transform=under, ha="center", va="top",
                  fontsize=6.5, color=_GREYS[1])
    # Six model names written out do not fit across the text width, so the group
    # carries its thesis code and the qualifier that separates the two sweeps.
    # The names themselves belong in the caption, which has the room.
    axes.set_xticks(range(len(groups)), [_fold_group_label(g[0]) for g in groups], fontsize=7)
    axes.tick_params(axis="x", which="major", length=0, pad=16)
    axes.set_ylabel("MAE (tahun)")
    axes.set_xlabel("Fold uji yang ditahan, per model", labelpad=8)
    _comma_ticks(axes)
    axes.margins(x=0.10, y=0.20)
    return _save(figure, path)


def sex_mae_figure(
    per_model: dict[str, Sequence[Any]], cfg: EvalConfig, path: str | Path
) -> Path:
    """MAE by recorded sex, with intervals, one group of bars per cell.

    The population is 1.86 : 1 female to male and ch03:146 keeps that as a stated
    limit rather than something the design corrects. The interval is what stops
    the smaller group's bar from being read as a difference: the male subset is
    where a gap would first appear as noise.
    """
    from .metrics import sex_metrics

    categories: list[str] = []
    for rows in per_model.values():
        for entry in sex_metrics(rows):
            if entry["sex"] not in categories:
                categories.append(entry["sex"])
    categories.sort()
    if not categories:
        raise ValueError("no cell in this set records a sex column")

    models = list(per_model)
    width = 0.8 / max(1, len(models))

    figure, axes = _figure(min(TEXT_WIDTH_IN, 1.5 * len(categories) + 2.6), 2.8)
    for index, model in enumerate(models):
        rows = per_model[model]
        values, lows, highs = [], [], []
        for sex in categories:
            errors = [abs(r.a_hat - r.a) for r in rows if (r.sex or "unknown") == sex]
            if not errors:
                values.append(math.nan)
                lows.append(0.0)
                highs.append(0.0)
                continue
            interval = _mae_interval(errors, cfg)
            values.append(interval.estimate)
            lows.append(interval.estimate - interval.low)
            highs.append(interval.high - interval.estimate)

        positions = [i - 0.4 + width * (index + 0.5) for i in range(len(categories))]
        axes.bar(
            positions,
            values,
            yerr=[lows, highs],
            width=width,
            label=run_title(model),
            color=_series_colour(index, len(models)),
            edgecolor="none",
            ecolor=_GREYS[1],
            error_kw={"elinewidth": 0.9, "capthick": 0.7},
            capsize=2,
        )

    axes.set_xticks(range(len(categories)), categories)
    axes.set_xlabel("Jenis kelamin")
    axes.set_ylabel("MAE (tahun)")
    _comma_ticks(axes)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.12),
        mode="expand",
        ncol=min(3, max(1, len(models))),
        borderaxespad=0.0,
    )
    return _save(figure, path)


def cost_figure(entries: Sequence[tuple[str, int, float]], path: str | Path) -> Path:
    """Wall-clock training cost per cell, from the per-epoch history.

    ``entries`` holds ``(label, epochs, total minutes)``. A campaign trained in
    time-capped sessions has a budget as a result, not as a footnote: the arms
    that were cut first were cut on this axis.
    """
    if not entries:
        raise ValueError("the cost figure needs at least one cell")

    labels = [e[0] for e in entries]
    minutes = [e[2] for e in entries]
    positions = list(range(len(entries) - 1, -1, -1))

    figure, axes = _figure(6.2, 0.34 * len(entries) + 1.6)
    axes.barh(positions, minutes, height=0.62, color=_GREYS[1], edgecolor="none")
    for (_label, epochs, total), y in zip(entries, positions, strict=True):
        axes.annotate(
            f"{total / 60.0:.2f} jam, {epochs} epoch",
            xy=(total, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )

    axes.set_yticks(positions, labels, fontsize=8)
    axes.set_xlabel("Waktu pelatihan (menit)")
    axes.margins(x=0.24)
    return _save(figure, path)


# --------------------------------------------------------------------------
# Representation and qualitative evidence
# --------------------------------------------------------------------------


def embedding_figure(
    coords: Sequence[Sequence[float]],
    ages: Sequence[float],
    path: str | Path,
    *,
    title: str = "",
    method: str = "t-SNE",
    color_label: str = "Usia kronologis (tahun)",
    cmap: str = "viridis",
    subtitle: str = "",
) -> Path:
    """Two-dimensional projection of the pooled feature, coloured by a per-image value.

    The claim behind an ordered distributional target is that the representation
    should be ordered too: a projection in which age runs along a path, rather
    than scattering, is what that looks like. ``viridis`` is monotone in
    lightness, so the ordering survives the thesis being printed in greyscale --
    which a categorical palette would not. ``magma`` is the other monotone
    choice, used where the colour is the predicted width rather than the age, so
    that two panels of the same points cannot be mistaken for each other. Both
    are drawn through ``_projection_cmap``, which trims the ends that vanish
    against white paper -- the pale top of ``magma`` above all, where the
    saturated widths pile up and would otherwise be the least visible points on
    a panel that exists to show them.

    ``subtitle`` carries the projection's settings. It is drawn inside the figure
    on purpose: what a t-SNE map looks like is decided by its perplexity and its
    seed, and a panel that travels into a chapter without them is one no reader
    can reproduce.

    What this figure is not: axes are unlabelled and unticked because neither
    t-SNE coordinate is a quantity, and distances on a t-SNE map are not
    distances. The reading it supports is whether the colour varies smoothly
    across the layout. ``representation_metrics`` is what measures that.
    """
    if len(coords) != len(ages):
        raise ValueError(f"{len(coords)} points against {len(ages)} values")
    if not coords:
        raise ValueError("the embedding figure needs at least one point")

    size, alpha = _projection_marker(len(coords))
    figure, axes = _figure(5.4, 4.6 if subtitle else 4.4)
    scatter = axes.scatter(
        [c[0] for c in coords],
        [c[1] for c in coords],
        c=list(ages),
        cmap=_projection_cmap(cmap),
        s=size,
        alpha=alpha,
        linewidths=0.3,
        edgecolors="white",
    )
    _projection_axes(axes, method)
    _projection_colorbar(figure, axes, scatter, color_label)

    if title:
        axes.set_title(title, fontsize=10, pad=6)
    if subtitle:
        axes.annotate(
            subtitle,
            xy=(0.5, -0.105),
            xycoords="axes fraction",
            ha="center",
            fontsize=7,
            color="0.35",
            annotation_clip=False,
        )
    return _save(figure, path)


def embedding_panel_figure(
    panels: Sequence[tuple[str, Sequence[Sequence[float]], Sequence[float]]],
    path: str | Path,
    *,
    color_label: str | Sequence[str] = "Usia kronologis (tahun)",
    cmap: str | Sequence[str] = "viridis",
    subtitle: str = "",
    shared_scale: bool = True,
) -> Path:
    """Several projections in one row, at text width, on one colour scale.

    Panels are ``(title, coords, values)``. Drawn as one file rather than as
    several included side by side, because two projections included at half the
    text width arrive at half the scale, and a page whose figure labels are 4 pt
    beside a table's 8 pt reads as two documents.

    ``shared_scale`` is the fairness switch and defaults to on. Three maps of the
    same subset carry the same ages, so one normalisation and one bar is the
    honest presentation: a per-panel scale would stretch each model's colours to
    its own extremes and manufacture a difference between representations that
    hold identical values. Turn it off only where the panels show *different*
    quantities -- age beside predicted width, say -- and each then carries its
    own bar and may carry its own map.

    What the figure cannot do, and what the caption has to say: a projection is
    fitted per model, so the coordinates of one panel mean nothing in another.
    Reading a ranking off the shapes is reading the projection, not the
    representation. ``representation_metrics`` is the comparison that binds.
    """
    if not panels:
        raise ValueError("the embedding panel needs at least one projection")
    for title, coords, values in panels:
        if len(coords) != len(values):
            raise ValueError(f"{title}: {len(coords)} points against {len(values)} values")
        if not len(coords):
            raise ValueError(f"{title}: a projection panel needs at least one point")

    columns = len(panels)
    maps = [cmap] * columns if isinstance(cmap, str) else list(cmap)
    labels = [color_label] * columns if isinstance(color_label, str) else list(color_label)
    if shared_scale and len(set(maps)) != 1:
        raise ValueError("a shared colour scale needs one colormap for every panel")

    limits = None
    if shared_scale:
        pooled = [float(v) for _, _, values in panels for v in values]
        limits = (min(pooled), max(pooled))

    width = TEXT_WIDTH_IN
    height = 2.15 if columns > 2 else 2.95
    figure, axes = _grid(1, columns, width, height)

    drawn = []
    for index, (title, coords, values) in enumerate(panels):
        panel = axes[0][index]
        size, alpha = _projection_marker(len(coords))
        scatter = panel.scatter(
            [c[0] for c in coords],
            [c[1] for c in coords],
            c=[float(v) for v in values],
            cmap=_projection_cmap(maps[index]),
            vmin=limits[0] if limits else None,
            vmax=limits[1] if limits else None,
            s=size,
            alpha=alpha,
            linewidths=0.25,
            edgecolors="white",
        )
        # `datalim` rather than the single-panel `box`: a row whose boxes are
        # each squared to their own data ends up with three panels of three
        # heights and three title baselines. Padding the limits instead keeps
        # the cells identical, and the aspect is still equal -- nothing is
        # stretched, the empty margin is simply where the shape ends.
        _projection_axes(panel)
        panel.set_aspect("equal", adjustable="datalim")
        panel.set_title(title, fontsize=8)
        drawn.append(scatter)
        if not shared_scale:
            _projection_colorbar(figure, panel, scatter, labels[index])

    if shared_scale:
        # One bar for the row, sized against the panels it describes. Placed
        # after every aspect has been squared, for the reason
        # `_projection_colorbar` gives.
        bar = figure.colorbar(
            drawn[0], ax=[panel for row in axes for panel in row],
            fraction=0.030, pad=0.015, aspect=24,
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2.0, width=0.5, pad=2.0)
        bar.set_label(labels[0])

    if subtitle:
        figure.supxlabel(subtitle, fontsize=7, color="0.35")
    return _save(figure, path)


def gradcam_panel_figure(
    panels: Sequence[tuple[str, Any, Any]], path: str | Path, *, alpha: float = 0.45
) -> Path:
    """Radiograph and attribution side by side, one row per case.

    ``panels`` holds ``(label, image, saliency)``. The point is anatomical
    plausibility, which no metric can report: an estimator that reads the
    dentition is a different object from one that reads the film border or the
    patient's mandibular outline, and both can reach the same MAE. Read as
    evidence about where the network looked, not as a claim that it is right.
    """
    if not panels:
        raise ValueError("the attribution panel needs at least one case")

    figure, axes = _grid(len(panels), 2, 7.2, 1.9 * len(panels))
    for row, (label, image, saliency) in enumerate(panels):
        left, right = axes[row][0], axes[row][1]
        left.imshow(image, cmap="gray", aspect="equal")
        left.set_ylabel(label, fontsize=8)
        right.imshow(image, cmap="gray", aspect="equal")
        # Opacity follows the attribution rather than covering the whole frame:
        # a flat overlay hides the anatomy the panel exists to be read against,
        # and the regions the map assigns nothing to are half the evidence.
        right.imshow(
            saliency,
            cmap="inferno",
            alpha=_scaled_alpha(saliency, alpha),
            aspect="equal",
        )
        for panel in (left, right):
            panel.set_xticks([])
            panel.set_yticks([])
        if row == 0:
            left.set_title("Masukan (CLAHE)", fontsize=9)
            right.set_title("Grad-CAM++", fontsize=9)
    return _save(figure, path)


def _scaled_alpha(saliency: Any, ceiling: float) -> Any:
    """Per-pixel opacity proportional to attribution, normalised to its own range."""
    import numpy as np

    values = np.asarray(saliency, dtype=float)
    span = float(values.max() - values.min())
    if span <= 0:
        return float(ceiling)
    return (values - float(values.min())) / span * float(ceiling)


def qualitative_cases_figure(
    cases: Sequence[tuple[str, Any, Sequence[float], Sequence[float], float, float]],
    path: str | Path,
    *,
    colour: str = _INK,
) -> Path:
    """Case radiograph beside its predicted distribution, one row each.

    ``cases`` holds ``(label, image, centres, probabilities, actual, predicted)``.
    The tables report the tail of the error distribution as a number; this is
    what one of its members looks like, and whether the predicted density was
    wide where it was wrong. A confident wrong curve and a wide wrong curve are
    different failures and only one of them the width branch was meant to catch.
    """
    if not cases:
        raise ValueError("the qualitative panel needs at least one case")

    # One y axis across the rows as well as one x: a curve autoscaled to its own
    # peak is drawn the same height whether it is narrow or spread, and the row
    # comparison this panel is built for disappears.
    figure, axes = _grid(len(cases), 2, 8.0, 1.9 * len(cases), sharey="col")
    peak = max(max(probabilities) for _l, _i, _c, probabilities, _a, _p in cases)
    for row, (label, image, centres, probabilities, actual, predicted) in enumerate(cases):
        left, right = axes[row][0], axes[row][1]
        left.imshow(image, cmap="gray", aspect="equal")
        left.set_ylabel(label, fontsize=8)
        left.set_xticks([])
        left.set_yticks([])

        right.plot(centres, probabilities, color=colour, linewidth=1.3)
        right.fill_between(centres, probabilities, color=colour, alpha=0.18)
        right.axvline(actual, color=_INK, linewidth=1.1, linestyle=(0, (4, 3)),
                      label=f"usia {_num(actual, 1)}")
        right.axvline(predicted, color=colour, linewidth=1.3, linestyle="-",
                      label=f"prediksi {_num(predicted, 1)}")
        right.set_xlim(*_age_limits(centres))
        right.set_ylim(0.0, peak * 1.12)
        _comma_ticks(right)
        right.set_ylabel("Probabilitas", fontsize=8)
        right.legend(frameon=False, fontsize=7)
        right.tick_params(labelsize=7)
        if row == len(cases) - 1:
            right.set_xlabel("Usia (tahun)", fontsize=8)
    return _save(figure, path)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


# The three Layer 1 cells, in the order chapter four meets them. Several figures
# are about the comparison rather than the campaign, and putting 22 arms on one
# axis makes that comparison unreadable.
MAIN_CELLS: tuple[str, ...] = ("M1_scalar", "M2_dldl_fixed", "M3_dldl_adaptive")
OOF_CELLS: tuple[str, ...] = ("oof_m1_scalar", "oof_m2_dldl_fixed", "oof_m3_dldl_adaptive")

# The warped-axis arms, deliberately NOT added to the two lists above. Those drive
# the cross-model figures the results chapter cites, and M4 is a post-registration
# extension: it gets its own panel rather than a place in the chapter's. Order is
# reference, estimate, control, which is the order the reading is made in.
WARP_CELLS: tuple[str, ...] = ("M4_ref", "M4_geo", "M4_ctl")
WARP_OOF_CELLS: tuple[str, ...] = ("oof_m4_ref", "oof_m4_geo", "oof_m4_ctl")


def _headline(runs: dict[str, Any]) -> dict[str, Any]:
    """The cells a cross-model figure should carry, or all of them if none match."""
    selected = {name: runs[name] for name in (*MAIN_CELLS, *OOF_CELLS) if name in runs}
    return selected or dict(runs)


def _ordered(runs: dict[str, Any]) -> list[Any]:
    """Main cells first, then everything else alphabetically."""
    rank = {name: index for index, name in enumerate((*MAIN_CELLS, *OOF_CELLS))}
    return sorted(runs.values(), key=lambda r: (rank.get(r.id, len(rank)), r.id))


def build_figures(
    runs_dir: str | Path,
    out_dir: str | Path,
    cfg: EvalConfig,
    *,
    subset: str = "test",
    metadata_csv: str | Path | None = None,
    cache_root: str | Path | None = None,
    sigma_max: float = 5.0,
    n_examples: int = 3,
    pairs: Sequence[tuple[str, str]] = (),
    schematic: bool = True,
    per_fold: bool = False,
) -> list[Path]:
    """Every figure the results chapter needs, from files already on disk.

    Four bands, in the order a reader meets them: the method, the data, the
    campaign read across cells, and then each cell on its own. Nothing here loads
    a checkpoint.

    Per-cell figures skip the Protocol B fold arms unless ``per_fold`` is set.
    Fifteen fold directories produce well over a hundred single-cell figures that
    no chapter cites, and the reading those arms support is the fold spread and
    the pooled table -- both drawn once, across the group. The representation and
    attribution panels appear only where
    ``panocnn explain`` has left ``features_<subset>.npz`` and
    ``gradcam_<subset>.npz`` beside the prediction table, and their absence is a
    campaign that has not run that step rather than an error.
    """
    from .tables import DEFAULT_PAIRS, load_runs

    out_dir = Path(out_dir)
    runs_dir = Path(runs_dir)
    written: list[Path] = []
    pairs = tuple(pairs) or DEFAULT_PAIRS

    if schematic:
        written.append(architecture_figure(out_dir / f"method_architecture.{FIGURE_EXT}"))

    if metadata_csv and Path(metadata_csv).is_file():
        from ..data.splits import load_metadata

        records = load_metadata(metadata_csv)
        ages = [float(r["age"]) for r in records]
        sexes = [str(r["sex"]) for r in records]
        written += [
            age_distribution_figure(ages, out_dir / f"data_age_hist.{FIGURE_EXT}"),
            sex_distribution_figure(sexes, out_dir / f"data_sex_bar.{FIGURE_EXT}"),
            age_by_sex_figure(ages, sexes, out_dir / f"data_age_by_sex.{FIGURE_EXT}"),
        ]

    runs = load_runs(runs_dir, subset=subset)
    if not runs:
        return written

    written += _campaign_figures(runs_dir, runs, out_dir, cfg, subset=subset, pairs=pairs)
    written += _preprocessing_figures(cache_root, runs, out_dir)

    for run in _ordered(runs):
        if not per_fold and _is_fold_run(run.id):
            continue
        written += _run_figures(
            runs_dir, run, out_dir, cfg, subset=subset, sigma_max=sigma_max,
            n_examples=n_examples, cache_root=cache_root,
        )
    return written


def _campaign_figures(
    runs_dir: Path,
    runs: dict[str, Any],
    out_dir: Path,
    cfg: EvalConfig,
    *,
    subset: str,
    pairs: Sequence[tuple[str, str]],
) -> list[Path]:
    """Figures that span cells: the comparison, the ablations, and the noise."""
    from .campaign import ablation_groups, fold_groups, seed_groups
    from .stats import saturation_fraction
    from .tables import load_runs

    written: list[Path] = []
    headline = _headline(runs)

    # The main claim, and the two readings that qualify it.
    standalone = [run for run in _ordered(runs) if not _is_fold_run(run.id)]
    written.append(
        forest_figure(
            [
                (run_title(run.id), *_interval_triple(run.errors, cfg), len(run.rows))
                for run in standalone
            ],
            out_dir / f"mae_forest.{FIGURE_EXT}",
        )
    )
    written.append(
        cumulative_error_figure(
            {run.id: run.rows for run in _ordered(headline)},
            out_dir / f"cumulative_error.{FIGURE_EXT}",
            marks=cfg.tolerance_years[:2] or (1.0,),
        )
    )
    # Two readings of the same quantity, and the chapter cites both. The main
    # comparison is three cells with their intervals; the census is every
    # standalone cell, which as grouped bars was seventeen bars per age group
    # under a legend longer than the axes.
    written.append(
        bucket_mae_figure(
            {run.id: run.rows for run in _ordered(headline)},
            cfg,
            out_dir / f"bucket_mae_selected.{FIGURE_EXT}",
            intervals=True,
        )
    )
    written.append(
        bucket_spread_figure(
            {run.id: run.rows for run in standalone},
            cfg,
            out_dir / f"bucket_mae.{FIGURE_EXT}",
        )
    )
    written.append(
        sex_mae_figure(
            {run.id: run.rows for run in _ordered(headline)},
            cfg,
            out_dir / f"sex_mae.{FIGURE_EXT}",
        )
    )

    spread_bearing = {run.id: run.rows for run in _ordered(headline) if run.has_spread}
    if spread_bearing:
        written.append(
            risk_coverage_figure(spread_bearing, out_dir / f"risk_coverage.{FIGURE_EXT}")
        )
        written.append(
            coverage_gap_figure(
                spread_bearing, cfg, out_dir / f"coverage_gap.{FIGURE_EXT}"
            )
        )

    # The warp arms read against each other, on their own axes. This is the panel
    # F0021 and F0022 register as their first outcome, and the one a per-cell
    # calibration plot cannot give: the claim is about the difference between the
    # three curves, not about any one of them.
    warp = {
        name: runs[name].rows
        for name in (*WARP_CELLS, *WARP_OOF_CELLS)
        if name in runs and runs[name].has_spread
    }
    if len(warp) > 1:
        written.append(
            coverage_gap_figure(warp, cfg, out_dir / f"coverage_gap_warp.{FIGURE_EXT}")
        )
        written.append(
            bucket_mae_figure(
                warp, cfg, out_dir / f"bucket_mae_warp.{FIGURE_EXT}", intervals=True
            )
        )

    # Per-image change, for the two comparisons that may carry one.
    for test_id, baseline_id in pairs:
        if test_id not in runs or baseline_id not in runs:
            continue
        baseline_by_id = {r.id: r.abs_err for r in runs[baseline_id].rows}
        shared = [
            (r.abs_err, baseline_by_id[r.id]) for r in runs[test_id].rows if r.id in baseline_by_id
        ]
        if not shared:
            continue
        written.append(
            paired_delta_figure(
                [a for a, _ in shared],
                [b for _, b in shared],
                out_dir / f"delta_{test_id}_vs_{baseline_id}.{FIGURE_EXT}",
                cfg,
                test_label=run_title(test_id),
                baseline_label=run_title(baseline_id),
            )
        )

    # Ablations, one panel per declared factor, on the factor's own axis.
    groups = ablation_groups(runs)
    panels = []
    for group in groups:
        arms = []
        for arm in group.arms:
            run = runs.get(arm.run_id)
            if run is None:
                continue
            estimate, low, high = _interval_triple(run.errors, cfg)
            arms.append((arm.label, arm.level, estimate, low, high, arm.is_reference))
        if len(arms) > 1:
            panels.append((group.title, group.axis_label, group.is_numeric, arms))
    if panels:
        written.append(ablation_panel_figure(panels, out_dir / f"ablations.{FIGURE_EXT}"))

    # Whether the width would have escaped a higher ceiling, or never moves.
    bound_group = next((g for g in groups if g.factor == "sigma_max"), None)
    if bound_group:
        points = []
        for arm in bound_group.arms:
            run = runs.get(arm.run_id)
            if run is None or not run.has_width or arm.level is None:
                continue
            fraction = saturation_fraction(
                [r.sigma for r in run.rows], arm.level, tolerance=cfg.saturation_tol
            )
            points.append((run_title(arm.run_id), arm.level, fraction))
        if len(points) > 1:
            written.append(
                saturation_curve_figure(points, out_dir / f"saturation_curve.{FIGURE_EXT}")
            )

    # The noise floor every "does not shift performance" reading rests on.
    seeds = [
        (
            run_title(group.label),
            [
                (seed, _mean(runs[run_id].errors))
                for seed, run_id in group.runs
                if run_id in runs
            ],
        )
        for group in seed_groups(runs_dir, runs)
    ]
    seeds = [(label, members) for label, members in seeds if len(members) > 1]
    if seeds:
        written.append(
            seed_variance_figure(
                seeds, out_dir / f"seed_variance.{FIGURE_EXT}", mde_years=cfg.mde_years
            )
        )

    # Protocol B: fold spread against the pooled value the concatenation bought.
    folds = fold_groups(runs_dir, runs)
    if folds:
        # The pooled table lives under its own subset, so it is absent from the
        # per-fold run set that produced these groups and has to be looked up
        # separately -- an out-of-fold directory holds predictions_oof.csv and no
        # predictions_test.csv at all.
        pooled_runs = load_runs(runs_dir, subset="oof") if subset != "oof" else runs
        entries = []
        for group in folds:
            members = [
                (fold, _mean(runs[run_id].errors))
                for fold, run_id in group.folds
                if run_id in runs
            ]
            if not members:
                continue
            pooled_id = f"oof_{group.model}"
            pooled = pooled_runs.get(pooled_id)
            title = run_title(pooled_id)
            entries.append(
                (
                    group.model if title == pooled_id else title,
                    members,
                    _mean(pooled.errors) if pooled else None,
                )
            )
        if entries:
            written.append(fold_mae_figure(entries, out_dir / f"fold_mae.{FIGURE_EXT}"))

    # What the campaign cost, which is why several arms were cut.
    costs = [
        (
            run_title(run.id),
            len(run.history),
            sum(float(e.get("seconds") or 0.0) for e in run.history) / 60.0,
        )
        for run in _ordered(runs)
        if run.history
    ]
    if costs:
        written.append(cost_figure(costs, out_dir / f"training_cost.{FIGURE_EXT}"))

    written += _representation_panels(runs_dir, runs, out_dir, subset=subset)

    return written


def _representation_panels(
    runs_dir: Path, runs: dict[str, Any], out_dir: Path, *, subset: str
) -> list[Path]:
    """The three main cells' representations, side by side, drawn once.

    A cross-cell band rather than a per-cell one, and that is the point: the
    ordinality reading in the report is a comparison between the three, so the
    panels that illustrate it have to be a comparison too. Three separately
    included single-cell maps are three figures a reader has to hold in their
    head; one file is a row they can read across, on one colour scale.

    Each PCA panel is titled with the share of variance its first component
    carries. Without it the row is misleading rather than merely limited: a
    representation that piles most of its variance on one direction draws as a
    clean ribbon and one that spreads it draws as a cloud, and a reader takes
    the ribbon for the better-ordered space -- which is the opposite of what the
    local readings in the same table say. The numbers come from
    ``representation_metrics``, the function the table is built from, so the
    panel and the row cannot disagree.

    Absent features mean ``panocnn explain`` has not run for those cells; the
    band is skipped, exactly as the per-cell projections are.
    """
    from .explain import (
        features_path,
        project_features,
        projection_caption,
        read_features,
        representation_metrics,
    )

    available = [name for name in MAIN_CELLS if name in runs]
    loaded: dict[str, tuple[list[str], Any, Any]] = {}
    for name in available:
        path = features_path(runs_dir / name, subset)
        if path.is_file():
            loaded[name] = read_features(path)
    if len(loaded) < 2:
        return []

    written: list[Path] = []
    for method, stem in (("pca", "representation_pca"), ("tsne", "representation_tsne")):
        panels, caption = [], ""
        for name, (_, features, ages) in loaded.items():
            coords, kept, label = project_features(features, method=method, orient_by=ages)
            title = run_title(name)
            if method == "pca":
                share = f"{representation_metrics(features, ages).pc1_variance * 100:.1f}"
                title += "\nPC1 memikul " + share.replace(".", ",") + "% ragam"
            panels.append((title, coords.tolist(), [float(ages[i]) for i in kept]))
            caption = projection_caption(label, len(kept))
        written.append(
            embedding_panel_figure(
                panels, out_dir / f"{stem}.{FIGURE_EXT}",
                subtitle=caption,
            )
        )

    # The width panel, beside the age panel of the same map. Same points, same
    # perplexity, same seed: the only difference is what the colour encodes, and
    # that is what makes "the width colours the map the way age does" a claim a
    # reader can check rather than take on the text's word.
    adaptive = "M3_dldl_adaptive"
    run = runs.get(adaptive)
    if adaptive in loaded and run is not None and getattr(run, "has_width", False):
        ids, features, ages = loaded[adaptive]
        coords, kept, label = project_features(features, method="tsne", orient_by=ages)
        width_of = {r.id: r.sigma for r in run.rows if r.sigma == r.sigma}
        pairs = [(position, width_of[ids[i]]) for position, i in enumerate(kept)
                 if ids[i] in width_of]
        if len(pairs) >= 2:
            caption = projection_caption(label, len(kept))
            if len(pairs) < len(kept):
                caption += rf"; {len(pairs)} di antaranya memiliki $\sigma$"
            written.append(
                embedding_panel_figure(
                    [
                        (
                            "diwarnai menurut usia",
                            coords.tolist(),
                            [float(ages[i]) for i in kept],
                        ),
                        (
                            r"diwarnai menurut $\sigma$ prediksi",
                            [coords[position].tolist() for position, _ in pairs],
                            [float(sigma) for _, sigma in pairs],
                        ),
                    ],
                    out_dir / f"representation_sigma.{FIGURE_EXT}",
                    color_label=("Usia kronologis (tahun)", r"$\sigma$ prediksi (tahun)"),
                    cmap=("viridis", "magma"),
                    subtitle=caption,
                    shared_scale=False,
                )
            )
    return written


def _is_fold_run(run_id: str) -> bool:
    """A Protocol B fold arm, which the fold figure reports and the forest omits."""
    stem, marker, tail = run_id.rpartition("_fold")
    return bool(stem and marker and tail.isdigit())


def _interval_triple(errors: Sequence[float], cfg: EvalConfig) -> tuple[float, float, float]:
    interval = _mae_interval(errors, cfg)
    return interval.estimate, interval.low, interval.high


def _preprocessing_figures(
    cache_root: str | Path | None, runs: dict[str, Any], out_dir: Path
) -> list[Path]:
    """The specimen panel, if a cache is mounted on the machine drawing figures."""
    if not cache_root or not Path(cache_root).is_dir():
        return []

    from .explain import preprocessing_stages

    reference = next(iter(_ordered(runs)), None)
    if reference is None or not reference.rows:
        return []

    # The median-age case, so the panel is not a picture of an extreme.
    row = sorted(reference.rows, key=lambda r: r.a)[len(reference.rows) // 2]
    try:
        stages = preprocessing_stages(cache_root, row)
    except OSError:
        return []
    if not stages:
        return []
    return [preprocessing_panel_figure(stages, out_dir / f"data_preprocessing.{FIGURE_EXT}")]


def _run_figures(
    runs_dir: Path,
    run: Any,
    out_dir: Path,
    cfg: EvalConfig,
    *,
    subset: str,
    sigma_max: float,
    n_examples: int,
    cache_root: str | Path | None,
) -> list[Path]:
    """Everything that concerns one cell on its own.

    ``sigma_max`` is only the fallback: a run whose snapshot names its own
    ceiling is drawn against that one.
    """
    from .campaign import snapshot_value

    stem = run.id
    own_max = snapshot_value(runs_dir, stem, "model.sigma.max")
    if isinstance(own_max, (int, float)) and not isinstance(own_max, bool):
        sigma_max = float(own_max)
    written = [
        # No title inside the axes: every one of these is included under a
        # caption that names the cell, and the two sat one line apart saying the
        # same thing. The parameter stays for a caller drawing one on its own.
        prediction_scatter_figure(run.rows, out_dir / f"{stem}_scatter.{FIGURE_EXT}"),
        residual_figure(run.rows, out_dir / f"{stem}_residual.{FIGURE_EXT}"),
        bland_altman_figure(
            run.rows, out_dir / f"{stem}_bland_altman.{FIGURE_EXT}", title=run_title(stem)
        ),
    ]

    if run.history:
        written.append(training_curve_figure(run.history, out_dir / f"{stem}_training.{FIGURE_EXT}"))

    if run.has_width:
        written.append(
            sigma_histogram_figure(
                [r.sigma for r in run.rows],
                sigma_max,
                out_dir / f"{stem}_sigma_hist.{FIGURE_EXT}",
                tolerance=cfg.saturation_tol,
            )
        )
        written.append(
            sigma_error_figure(run.rows, out_dir / f"{stem}_sigma_error.{FIGURE_EXT}")
        )
        written.append(
            sigma_by_group_figure(
                run.rows,
                out_dir / f"{stem}_sigma_by_age.{FIGURE_EXT}",
                cfg,
                by="age",
                sigma_max=sigma_max,
            )
        )
        written.append(
            sigma_by_group_figure(
                run.rows,
                out_dir / f"{stem}_sigma_by_sex.{FIGURE_EXT}",
                cfg,
                by="sex",
                sigma_max=sigma_max,
            )
        )

    if run.has_spread:
        written.append(calibration_figure(run.rows, out_dir / f"{stem}_calibration.{FIGURE_EXT}"))

    curves_path = runs_dir / stem / f"distributions_{subset}.npz"
    if curves_path.is_file():
        written.append(
            _examples_for(run, curves_path, out_dir / f"{stem}_curves.{FIGURE_EXT}", n_examples)
        )
        if run.has_spread:
            written.append(
                _examples_by_width(
                    run, curves_path, out_dir / f"{stem}_curves_by_width.{FIGURE_EXT}"
                )
            )

    written += _explain_figures(
        runs_dir, run, out_dir, subset=subset, cache_root=cache_root, curves_path=curves_path
    )
    return written


def _projection_figures(features_file: Path, run: Any, out_dir: Path, stem: str) -> list[Path]:
    """The projections of one cell's pooled feature: t-SNE, PCA, and width.

    Three panels rather than one, because the chapter asks two different
    questions of the same points and a single map answers neither cleanly:

    * **t-SNE, coloured by age.** Local structure. Whether images near each other
      in the representation are near each other in age.
    * **PCA, coloured by age.** Global structure, which is what the ordering
      claim actually is, and which t-SNE distorts by construction. Age running
      along PC1 is checkable; ``spearman_pc1`` in the report is the check.
    * **t-SNE, coloured by predicted width.** Drawn only where the head predicts
      one. It asks whether the images the model calls ambiguous sit together in
      the representation or scatter through it -- a question about the
      distributional output specifically, and one the age-coloured panel cannot
      answer. Widths come from the prediction table, matched to the features by
      image id rather than by position: the two files are written by different
      passes and nothing guarantees their order agrees.
    """
    from .explain import project_features, projection_caption, read_features

    ids, features, ages = read_features(features_file)
    written: list[Path] = []

    for method, suffix in (("tsne", "embedding"), ("pca", "embedding_pca")):
        coords, kept, label = project_features(features, method=method, orient_by=ages)
        written.append(
            embedding_figure(
                coords.tolist(),
                [float(ages[i]) for i in kept],
                out_dir / f"{stem}_{suffix}.{FIGURE_EXT}",
                title=run_title(stem),
                method=label,
                subtitle=projection_caption(label, len(kept)),
            )
        )
        if method != "tsne" or not run.has_width:
            continue

        width_of = {r.id: r.sigma for r in run.rows if r.sigma == r.sigma}
        widths = [(position, width_of[ids[i]]) for position, i in enumerate(kept)
                  if ids[i] in width_of]
        if len(widths) < 2:
            continue

        # The layout is the one above -- same points, same perplexity -- so the
        # caption states the n the projection was computed on. Where the table
        # has a width for fewer of them, the panel draws fewer, and says so
        # rather than letting the two n's read as the same number.
        caption = projection_caption(label, len(kept))
        if len(widths) < len(kept):
            caption += f"; {len(widths)} di antaranya memiliki $\\sigma$"
        written.append(
            embedding_figure(
                [coords[position].tolist() for position, _ in widths],
                [float(sigma) for _, sigma in widths],
                out_dir / f"{stem}_embedding_sigma.{FIGURE_EXT}",
                title=run_title(stem),
                method=label,
                color_label=r"$\sigma$ prediksi (tahun)",
                cmap="magma",
                subtitle=caption,
            )
        )
    return written


def _explain_figures(
    runs_dir: Path,
    run: Any,
    out_dir: Path,
    *,
    subset: str,
    cache_root: str | Path | None,
    curves_path: Path,
) -> list[Path]:
    """Projection and attribution, where ``panocnn explain`` has left its files."""
    from .explain import cam_path, features_path

    stem = run.id
    written: list[Path] = []

    features_file = features_path(runs_dir / stem, subset)
    if features_file.is_file():
        written += _projection_figures(features_file, run, out_dir, stem)

    cams_file = cam_path(runs_dir / stem, subset)
    if not cams_file.is_file() or not cache_root:
        return written

    from .explain import cached_image, read_cams, select_cases

    resolution_dirs = sorted(
        p for p in Path(cache_root).iterdir() if p.is_dir() and p.name.startswith("img_")
    )
    if not resolution_dirs:
        return written

    cam_ids, cams = read_cams(cams_file)
    index_of = {image_id: i for i, image_id in enumerate(cam_ids)}
    cases = [(label, row) for label, row in select_cases(run.rows) if row.id in index_of]
    if not cases:
        return written

    # The cache directory the run trained on is unknown here, so the panel takes
    # the largest available: an attribution map resized to it is honest, and the
    # ablation arms differ in resolution rather than in content.
    directory = resolution_dirs[-1]
    try:
        images = [(label, row, cached_image(directory, row)) for label, row in cases]
    except (FileNotFoundError, OSError):
        return written

    written.append(
        gradcam_panel_figure(
            [(label, image, cams[index_of[row.id]]) for label, row, image in images],
            out_dir / f"{stem}_gradcam.{FIGURE_EXT}",
        )
    )

    if curves_path.is_file():
        from .predict import read_distributions

        ids, probabilities, centers = read_distributions(curves_path)
        curve_of = {image_id: i for i, image_id in enumerate(ids)}
        panels = [
            (
                label,
                image,
                centers.tolist(),
                probabilities[curve_of[row.id]].tolist(),
                row.a,
                row.a_hat,
            )
            for label, row, image in images
            if row.id in curve_of
        ]
        if panels:
            written.append(
                qualitative_cases_figure(
                    panels, out_dir / f"{stem}_cases.{FIGURE_EXT}",
                    colour=_formulation_colour(run.rows),
                )
            )
    return written


def _examples_for(run: Any, curves_path: Path, out_path: Path, n_examples: int) -> Path:
    """Pick spread-apart example cases: youngest, median, oldest.

    Chosen by age rather than by error, and fixed in code rather than by hand, so
    the figure cannot become a display of the cases that happened to look best.
    """
    from .predict import read_distributions

    ids, probabilities, centers = read_distributions(curves_path)
    index_of = {image_id: i for i, image_id in enumerate(ids)}

    by_age = sorted((r for r in run.rows if r.id in index_of), key=lambda r: r.a)
    if not by_age:
        raise ValueError(f"{curves_path}: no prediction row matches any stored distribution")

    picks = [by_age[0], by_age[len(by_age) // 2], by_age[-1]][:n_examples]
    labels = ["termuda", "median", "tertua"][: len(picks)]

    curves = [
        (label, probabilities[index_of[row.id]].tolist(), row.a, row.a_hat)
        for label, row in zip(labels, picks, strict=True)
    ]
    return distribution_examples_figure(centers.tolist(), curves, out_path)


def _examples_by_width(run: Any, curves_path: Path, out_path: Path) -> Path:
    """The same figure, picked by predicted spread instead of by age.

    Picking by age answers whether the curve moves with the subject. Picking by
    spread answers whether it has a shape at all: if the narrowest and the widest
    predicted density are the same width on the page, the model outputs a
    location and calls it a distribution, and no correlation table shows that as
    directly as two curves on one axis.
    """
    from .predict import read_distributions

    ids, probabilities, centers = read_distributions(curves_path)
    index_of = {image_id: i for i, image_id in enumerate(ids)}

    usable = [r for r in run.rows if r.id in index_of and r.s == r.s]
    if not usable:
        raise ValueError(f"{curves_path}: no row carries both a stored curve and a spread")

    by_width = sorted(usable, key=lambda r: r.s)
    picks = [by_width[0], by_width[len(by_width) // 2], by_width[-1]]
    labels = ["sebaran tersempit", "sebaran median", "sebaran terlebar"]

    curves = [
        (
            f"{label} ($s = {row.s:.2f}$)",
            probabilities[index_of[row.id]].tolist(),
            row.a,
            row.a_hat,
        )
        for label, row in zip(labels, picks, strict=True)
    ]
    return distribution_examples_figure(centers.tolist(), curves, out_path)
