"""TMI Figure 2: behaviour of the discrete adaptive-width objective and simulation controls.

Inputs (F0042, committed, no new computation): result/nb12/step_b.csv (sigma* vs residual),
step_c.csv (population fixed point), step_e_fits.csv (72 simulation fits).
Outputs: fig2_mechanism.{pdf,tif,png} next to this file.

    python make_fig2.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import ieee_style as S

HERE = Path(__file__).resolve().parent
NB12 = HERE.parent / "result" / "nb12"
TRAINED_SIGMA = (2.34, 6.11)   # dental M3 widths, sigma_max = 8 run (F0009, MECHANISM.md section 4).
                               # NOT the evaluated head (m3_dldl_adaptive, sigma_max = 5). Caption must say so.
SIGMA_MAX = 8.0


def rows(name: str) -> list[dict]:
    with open(NB12 / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def panel_a(ax) -> None:
    """sigma* minimising KL(q_sigma || p) against the residual r = a - mean(p), s = 4."""
    b = rows("step_b.csv")
    series = [("gaussian", 40.0, S.BLUE, "-", "Gaussian $p$, interior ($a$ = 40 y)"),
              ("skew", 40.0, S.ORANGE, "--", "Skewed $p$, interior ($a$ = 40 y)"),
              ("gaussian", 4.0, S.AQUA, ":", "Gaussian $p$, grid edge ($a$ = 4 y)")]
    for p, age, color, ls, label in series:
        pts = sorted((float(r["r"]), float(r["sigma_star"])) for r in b
                     if r["p"] == p and float(r["s"]) == 4.0 and float(r["age"]) == age)
        x, y = np.array(pts).T
        ax.plot(x, y, ls=ls, color=color, lw=1.6, label=label)
    ax.axhline(SIGMA_MAX, color=S.INK2, lw=0.6, ls=(0, (1, 2)))
    ax.text(-4.5, SIGMA_MAX + 0.12, r"$\sigma_{\max}$", ha="left", va="bottom", fontsize=7, color=S.INK2)
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, 13.4)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel(r"Residual $r = a - \mu$ (y)")
    ax.set_ylabel(r"Optimal $\sigma^\ast$ (y)")
    ax.set_title("Width optimum against residual (head spread $s$ = 4 y)", loc="left")
    ax.legend(loc="upper right", handlelength=2.4, borderaxespad=0.1, labelspacing=0.25)


def panel_b(ax) -> None:
    """Population-optimal width against the conditional SD of age, lambda = 0.05."""
    c = rows("step_c.csv")
    ax.axhspan(*TRAINED_SIGMA, color="#f0f0f0", zorder=0, lw=0)
    ax.text(5.95, TRAINED_SIGMA[1] - 0.15, "range of trained widths,\ndental adaptive head",
            fontsize=6.5, color=S.INK2, va="top", ha="right")
    approx = sorted((float(r["sd"]), float(r["sigma_star_gaussian"])) for r in c if r["m"] == "30.0")
    x, y = np.array(approx).T
    ax.plot(x, y, color=S.NEUTRAL, lw=1.2, ls="--", label="Gaussian approximation", zorder=2)
    for m, color, mk, label in (("30.0", S.BLUE, "o", "Exact, mean age 30 y"),
                                ("5.0", S.AQUA, "^", "Exact, mean age 5 y")):
        pts = sorted((float(r["sd"]), float(r["sigma_star"])) for r in c if r["m"] == m)
        x, y = np.array(pts).T
        ax.plot(x, y, ls="none", marker=mk, color=color, markeredgecolor="white",
                markeredgewidth=0.5, markersize=4.2, label=label, zorder=3)
    ax.axhline(SIGMA_MAX, color=S.INK2, lw=0.6, ls=(0, (1, 2)))
    ax.text(6.0, SIGMA_MAX + 0.12, r"$\sigma_{\max}$", ha="right",
            va="bottom", fontsize=7, color=S.INK2)
    ax.set_xlim(-0.1, 6.0)
    ax.set_ylim(0, 9.2)
    ax.set_xlabel(r"Conditional SD of age given image, $\sqrt{V(x)}$ (y)")
    ax.set_ylabel(r"Optimal $\sigma^\ast$ (y)")
    ax.set_title(r"Population optimum ($\lambda$ = 0.05, $\sigma_0$ = 2 y)", loc="left")
    ax.legend(loc="lower right", handlelength=2.0, borderaxespad=0.2)


CANDS = [("sigma", "DLDL", S.ORANGE, "s", "--", r"DLDL learned width $\sigma$"),
         ("s", "DLDL", S.AQUA, "^", ":", r"DLDL head spread $s$"),
         ("scale", "NLL", S.BLUE, "o", "-", "Gaussian-likelihood scale")]


def fits() -> list[dict]:
    return rows("step_e_fits.csv")


def panel_c(ax) -> None:
    """S2 (image-visible difficulty beyond age): width change vs predicted-age-only, by n."""
    f = [r for r in fits() if r["scenario"] == "S2"]
    ns = sorted({int(r["n"]) for r in f})
    orc = defaultdict(list)
    for r in f:
        orc[int(r["n"])].append(100 * float(r["dW_oracle"]))
    xs = np.array(ns, float)
    ax.fill_between(xs, [min(orc[n]) for n in ns], [max(orc[n]) for n in ns], color="#ececec", lw=0, zorder=0)
    ax.plot(xs, [np.mean(orc[n]) for n in ns], color=S.NEUTRAL, ls=(0, (1, 1.5)), lw=1.4,
            label="Oracle (posterior SD), range shaded", zorder=1)
    rng = np.random.default_rng(0)
    for key, model, color, mk, ls, label in CANDS:
        per = defaultdict(list)
        for r in f:
            if r["model"] == model and r[f"dW_{key}"]:
                per[int(r["n"])].append(100 * float(r[f"dW_{key}"]))
        ax.plot(xs, [np.mean(per[n]) for n in ns], ls=ls, color=color, marker=mk, markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3)
        for n in ns:
            jit = n * np.exp(rng.uniform(-0.06, 0.06, len(per[n])))
            ax.plot(jit, per[n], ls="none", marker=mk, markersize=2.2, color=color, alpha=0.55, zorder=2,
                    markeredgewidth=0)
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n:,}" for n in ns])
    ax.minorticks_off()
    ax.set_xlim(700, 36000)
    ax.set_xlabel("Development sample size $n$")
    ax.set_ylabel(r"$\Delta W$ (%)")
    ax.set_title("Visible-noise scenario", loc="left")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[:1], l[:1], loc="lower left", handlelength=2.4, borderaxespad=0.2)  # candidates share the (d) legend


def panel_d(ax) -> None:
    """All scenarios, all n and seeds: the test does not credit varying widths without signal."""
    f = fits()
    scen = [("S0", "constant"), ("S1", "age-driven"),
            ("S2", "visible"), ("S3", "hidden")]
    ax.axhspan(-2, 2, color="#f0f0f0", lw=0, zorder=0)
    ax.text(3.45, 2.15, "±2% resolution", ha="right", va="bottom", fontsize=6.5, color=S.INK2)
    rng = np.random.default_rng(1)
    for j, (key, model, color, mk, _ls, label) in enumerate(CANDS):
        for i, (sc, _) in enumerate(scen):
            v = [100 * float(r[f"dW_{key}"]) for r in f
                 if r["scenario"] == sc and r["model"] == model and r[f"dW_{key}"]]
            x = i + (j - 1) * 0.24 + rng.uniform(-0.05, 0.05, len(v))
            ax.plot(x, v, ls="none", marker=mk, markersize=3.2, color=color, alpha=0.8,
                    markeredgecolor="white", markeredgewidth=0.3)
            ax.plot([i + (j - 1) * 0.24 - 0.09, i + (j - 1) * 0.24 + 0.09], [np.mean(v)] * 2,
                    color=S.INK, lw=1.0)
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([t for _, t in scen])
    ax.set_xlabel("Noise scenario")
    ax.set_xlim(-0.55, len(scen) - 0.45)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"$\Delta W$ (%)")
    ax.set_title("All scenarios, $n$ and seeds (bar = mean)", loc="left")
    h = [S.plt.Line2D([], [], ls="none", marker=mk, color=color, markersize=4, markeredgecolor="white",
                      markeredgewidth=0.3) for _k, _m, color, mk, _ls, _l in CANDS]
    ax.legend(h, [lab for *_, lab in CANDS], loc="lower left", handletextpad=0.3, borderaxespad=0.2)


def main() -> None:
    S.apply()
    fig, ax = S.plt.subplots(2, 2, figsize=(S.TWO_COL, 3.6))
    for fn, a, letter in ((panel_a, ax[0, 0], "a"), (panel_b, ax[0, 1], "b"),
                          (panel_c, ax[1, 0], "c"), (panel_d, ax[1, 1], "d")):
        fn(a)
        S.panel_label(a, letter, x=-0.12, y=1.04)
    lo = min(ax[1, 0].get_ylim()[0], ax[1, 1].get_ylim()[0])
    hi = max(ax[1, 0].get_ylim()[1], ax[1, 1].get_ylim()[1])
    for a in ax[1]:
        a.set_ylim(lo, hi)
    fig.tight_layout(h_pad=1.0, w_pad=2.0)
    S.save(fig, "fig2_mechanism", HERE)
    print("wrote", HERE / "fig2_mechanism.pdf")


if __name__ == "__main__":
    main()
