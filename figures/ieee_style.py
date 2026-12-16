"""Shared IEEE TMI figure style.

IEEE graphics guidance: one column 3.5 in (88.9 mm), two columns 7.16 in (181.9 mm), fonts
Arial/Helvetica/Times at >= 8 pt in print (7 pt minimum for subscripts and tick labels),
vector PDF/EPS with embedded fonts, or raster TIFF at >= 600 dpi for line art.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ONE_COL, TWO_COL = 3.5, 7.16  # inches

# dataviz reference palette, slots 1-3 validated all-pairs (CVD dE >= 12.6), light surface
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#595959", "#e6e6e6", "#8c8c8c"

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",  # embed TrueType, editable text
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}


def apply() -> None:
    plt.rcParams.update(RC)


def panel_label(ax, letter: str, x: float = -0.16, y: float = 1.04) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold",
            color=INK, va="bottom", ha="left")


def save(fig, stem: str, here: Path) -> None:
    """Vector PDF for submission, 600 dpi TIFF (LZW) for the IEEE upload checker, PNG preview."""
    fig.savefig(here / f"{stem}.pdf")
    fig.savefig(here / f"{stem}.png", dpi=200)
    tif = here / f"{stem}.tif"
    fig.savefig(tif, dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    from PIL import Image  # IEEE checkers reject alpha channels: flatten to RGB
    with Image.open(tif) as im:
        rgb = im.convert("RGB")
    rgb.save(tif, compression="tiff_lzw", dpi=(600, 600))
