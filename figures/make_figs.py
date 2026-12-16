"""TMI Figures 4 and 5 from committed analysis tables (no training, no new statistics).

Inputs
  result/nb19/analysis/bands.csv, comparison.csv, mechanism.csv, referral.csv
                                             (dental, F0049 registered, seeds 42/1337/2718)
  result/nb17/b1_unc/b1_unc/preds, result/nb19/s1/s1/preds
                                             (dental M3 predictions: large-error counts only)
  result/nb18/d2_analysis/bands.csv, comparison.csv, mechanism.csv
                                             (brain MRI, F0048 registered, 3 seeds)
Outputs: fig4_band_coverage_width.{pdf,tif,png}, fig5_replication_referral.{pdf,tif,png}, next to
this file, in the shared IEEE style (`ieee_style.py`). Provenance notes live in the captions
(FIGURES.md), not inside the figures.

    python make_figs.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import ieee_style as S

plt = S.plt
HERE = Path(__file__).resolve().parent
WS = HERE.parent
DENT = WS / "result" / "nb19" / "analysis"
DENT_PREDS = {42: WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds" / "M3_dldl_adaptive",
              1337: WS / "result" / "nb19" / "s1" / "s1" / "preds" / "M3_dldl_adaptive_s1337",
              2718: WS / "result" / "nb19" / "s1" / "s1" / "preds" / "M3_dldl_adaptive_s2718"}
BRAIN = WS / "result" / "nb18" / "d2_analysis"
CI = WS / "result" / "analysis"            # analysis/reporting_intervals.py
E2E = WS / "result" / "nb21" / "analysis"   # F0090 end-to-end Laplace heads
BETA = WS / "result" / "nb23" / "analysis"  # F0092 beta-NLL brain Laplace head

C = {"age_only": S.BLUE, "u": S.ORANGE, "abs": S.AQUA, "age+u": S.ORANGE}
INK, INK2 = S.INK, S.INK2
MARK = {"age_only": "o", "u": "s", "abs": "^", "age+u": "s"}
STYLE = {"age_only": "-", "u": "--", "abs": ":", "age+u": "--"}
LABEL = {"age_only": r"Age scale $g(\hat a)$", "u": r"Uncertainty scale $s$", "abs": "Fixed width",
         "age+u": r"Age + uncertainty"}
BANDS = ["<20", "20-30", "30-40", "40-50", "50-60", "60+"]


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, stem: str) -> None:
    S.save(fig, stem, HERE)


def wilson(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion p observed on n cases."""
    if n <= 0 or not np.isfinite(p):
        return np.nan, np.nan
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ci_band(ax, xs, lo, hi, color, dx: float = 0.0) -> None:
    """Shade contiguous runs; isolated points get a thin error bar."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo)
    ax.fill_between(xs, lo, hi, where=ok, color=color, alpha=0.16, lw=0, zorder=0.5,
                    interpolate=False)
    for i in np.where(ok)[0]:
        left = i > 0 and ok[i - 1]
        right = i < len(ok) - 1 and ok[i + 1]
        if not (left or right):
            ax.plot([xs[i] + dx, xs[i] + dx], [lo[i], hi[i]], color=color, lw=1.2, alpha=0.55, zorder=0.5)


# ----------------------------------------------------------------------------- Figure 4
def fig4() -> None:
    table = rows(CI / "bands_ci.csv")                          # analysis/reporting_intervals.py
    cols = [(title, [r for r in table if r["panel"] == panel]) for title, panel in (
        ("Dental, internal test (n=521)", "dental_internal"),
        ("Dental, external BRAR (n=988)", "dental_external"),
        ("Brain MRI, internal test (n=362)", "brain_internal"))]
    fig, ax = plt.subplots(2, 3, figsize=(S.TWO_COL, 2.8))
    for j, (title, tab) in enumerate(cols):
        for dx, scale in ((-0.16, "abs"), (0.0, "age_only"), (0.16, "u")):
            pts = {r["band"]: r for r in tab if r["scale"] == scale}
            xs = [i + dx for i in range(len(BANDS))]         # missing bands break the line
            for k, key, ci, scale_y in ((0, "coverage", "coverage", 100), (1, "mean_width", "width", 1)):
                ys, lo, hi = ([float(pts[b][c]) * scale_y if b in pts else np.nan for b in BANDS]
                              for c in (key, ci + "_lo", ci + "_hi"))
                ax[k, j].vlines(xs, lo, hi, color=C[scale], lw=0.9, alpha=0.7, zorder=1.5)
                ax[k, j].plot(xs, ys, STYLE[scale], marker=MARK[scale], color=C[scale], markersize=4.2,
                              markeredgecolor="white", markeredgewidth=0.5, label=LABEL[scale])
        ns = {r["band"]: r["n"] for r in tab if r["scale"] == "age_only"}
        ax[0, j].axhline(90, color=INK2, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax[0, j].set_title(title, loc="left")
        ax[0, j].set_ylim(27, 103)
        ax[0, j].set_yticks([40, 60, 80, 100])
        for k in (0, 1):
            ax[k, j].set_xticks(range(len(BANDS)))
            ax[k, j].set_xlim(-0.4, len(BANDS) - 0.6)
            S.panel_label(ax[k, j], "abcdef"[3 * k + j], x=-0.2, y=1.03)
        ax[0, j].set_xticklabels([])
        ax[1, j].set_xticklabels([f"{b}\n{ns.get(b, '–')}" for b in BANDS], fontsize=6.5)
    ax[0, 0].set_ylabel("Coverage (%)")
    ax[1, 0].set_ylabel("Mean width (y)")
    ax[1, 1].set_xlabel(r"True-age band (y) and $n$ per band")
    ax[0, 2].text(3.5, 90.8, "nominal", color=INK2, fontsize=6.5, ha="right", va="bottom")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=1.4)
    save(fig, "fig4_band_coverage_width")


# ----------------------------------------------------------------------------- Figure 5
DENT_HEADS = [("M2_dldl_fixed", "s", "DLDL fixed"), ("M3_dldl_adaptive", "s", "DLDL adaptive"),
              ("B1_CORAL", "s", "CORAL"), ("B1_DEX", "s", "DEX")]


def n_big() -> dict[str, int]:
    """Seed-mean number of large errors (|e| > 5 y) of the dental M3 head, internal and BRAR."""
    out = defaultdict(list)
    for p in DENT_PREDS.values():
        t = np.load(str(p) + "_test.npz")
        b = np.load(str(p) + "_brar.npz")
        out["internal"].append(int((np.abs(t["a_hat"] - t["age"]) > 5).sum()))
        out["external_E0"].append(int((np.abs(b["a_hat"] - np.load(str(p) + "_brar_age.npy")) > 5).sum()))
    return {k: int(round(np.mean(v))) for k, v in out.items()}
BRAIN_HEADS = [("dldl", "spread", "SFCN DLDL fixed"), ("adaptive", "spread", "SFCN adaptive"),
               ("laplace", "scale", "SFCN Laplace SG")]
POP_D = {"internal": "internal", "external_E0": "external"}


def fig5() -> None:
    dmech = rows(DENT / "mechanism.csv")                       # one row per seed
    bmech = rows(BRAIN / "mechanism.csv")
    dorc = [r for r in rows(DENT / "comparison.csv") if r["alpha"] == "0.1" and r["scale"] == "age+u"]
    borc = [r for r in rows(BRAIN / "comparison.csv") if r["alpha"] == "0.1" and r["scale"] == "age+u"]
    ref = rows(DENT / "referral.csv")                          # one row per seed and workload
    nbig = n_big()

    # Explicit margins: every label and legend stays inside the two-column width, so the tight
    # crop neither leaves a blank strip nor makes LaTeX shrink the figure.
    fig = plt.figure(figsize=(S.TWO_COL, 2.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.95, 0.8, 0.8], wspace=0.42,
                          left=0.137, right=0.985, bottom=0.14, top=0.80)
    a_mech, a_orc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    a_r1 = fig.add_subplot(gs[0, 2])
    a_r2 = fig.add_subplot(gs[0, 3], sharey=a_r1)

    # one entry per head: label, {pop: mean partial rho}, {pop: (oracle, lo, hi)}
    e2e_mech = defaultdict(list)
    for r in rows(E2E / "mechanism.csv"):
        e2e_mech[(r["arm"], r["population"])].append(float(r["partial_rho_err_u_given_ahat"]))
    e2e_orc = {(r["arm"], r["population"]): r for r in rows(E2E / "comparison.csv")
               if r["alpha"] == "0.1" and r["scale"] == "age+u"}
    oracle = lambda r: tuple(float(r[k]) for k in ("oracle_delta_pct", "oracle_ci_low", "oracle_ci_high"))
    dagg = defaultdict(list)
    for r in dmech:
        dagg[(r["model"], r["feature"], r["population"])].append(float(r["partial_rho_err_u_given_ahat"]))
    agg = defaultdict(list)
    for r in bmech:
        agg[(r["head"], r["feature"], r["population"])].append(float(r["partial_rho_err_u_given_ahat"]))
    entries = []
    for model, feat, lab in DENT_HEADS:
        entries.append((lab, {p: np.mean(dagg[(model, feat, pop)]) for pop, p in POP_D.items()},
                        {POP_D[r["population"]]: oracle(r) for r in dorc
                         if r["model"] == model and r["feature"] == feat and r["population"] in POP_D}))
    entries.append(("Laplace e2e", {p: np.mean(e2e_mech[("H1_LAPLACE", pop)]) for pop, p in POP_D.items()},
                    {p: oracle(e2e_orc[("H1_LAPLACE", pop)]) for pop, p in POP_D.items()}))
    for head, feat, lab in BRAIN_HEADS:
        entries.append((lab, {p: np.mean(agg[(head, feat, pop)]) for pop, p in POP_D.items()},
                        {POP_D[r["population"]]: oracle(r) for r in borc
                         if r["head"] == head and r["population"] in POP_D}))
    beta_mech = defaultdict(list)
    for r in rows(BETA / "mechanism.csv"):
        beta_mech[(r["arm"], r["population"])].append(float(r["partial_rho_err_u_given_ahat"]))
    beta_orc = {(r["arm"], r["population"]): r for r in rows(BETA / "comparison.csv")
                if r["alpha"] == "0.1" and r["scale"] == "age+u"}
    entries.append(("SFCN Laplace β-NLL",
                    {p: np.mean(beta_mech[("laplace_beta", pop)]) for pop, p in POP_D.items()},
                    {p: oracle(beta_orc[("laplace_beta", pop)]) for pop, p in POP_D.items()}))
    n_brain = len(BRAIN_HEADS) + 1

    labels = [e[0] for e in entries]
    y = np.arange(len(labels))[::-1].astype(float)
    off = {"internal": 0.15, "external": -0.15}
    pop_style = {"internal": dict(marker="o", color=C["age_only"]),
                 "external": dict(marker="D", color=C["u"])}

    # (a) partial Spearman(|e|, log u | a_hat)
    for i, (_, mech, _) in enumerate(entries):
        for p, v in mech.items():
            a_mech.plot(v, y[i] + off[p], ls="none", markeredgecolor="white", **pop_style[p])
    a_mech.axvline(0, color=INK2, lw=0.6)
    a_mech.set_yticks(y)
    a_mech.set_yticklabels(labels)
    a_mech.set_xlabel(r"Partial Spearman given $\hat a$")
    a_mech.set_title(r"Error signal beyond age", loc="left")

    # (b) oracle-matched width change, age+u vs age-only, 90%; off-scale points marked at the edge
    XMIN, XMAX = -18, 15
    a_orc.axvspan(-5, 5, color="#f2f2f2", zorder=0)
    for i, (_, _, orc) in enumerate(entries):
        for p, (v, lo, hi) in orc.items():
            if v < XMIN:
                a_orc.plot(XMIN + 0.6, y[i] + off[p], ls="none", marker="<", color=pop_style[p]["color"],
                           markeredgecolor="white")
                a_orc.text(XMIN + 1.8, y[i] + off[p], f"−{abs(v):.0f}", va="center", ha="left", fontsize=6,
                           color=INK2)
                continue
            a_orc.errorbar(v, y[i] + off[p], xerr=[[v - lo], [hi - v]], ls="none", elinewidth=1.2,
                           capsize=0, markeredgecolor="white", **pop_style[p])
    a_orc.axvline(0, color=INK2, lw=0.6)
    a_orc.set_xlim(XMIN, XMAX)
    a_orc.set_yticks(y)
    a_orc.set_yticklabels([])
    a_orc.set_xlabel(r"Coverage-matched $\Delta W$ (%)")
    a_orc.set_title(r"Width, age + uncertainty", loc="left")
    a_orc.text(0, len(labels) - 0.25, "±5%", ha="center", va="center", fontsize=6.5, color=INK2)
    for a in (a_mech, a_orc):
        a.axhline(n_brain - 0.5, color=INK2, lw=0.6, ls=":")
        a.set_ylim(-0.6, len(labels) + 0.1)
        a.grid(axis="y", visible=False)
    a_mech.text(1.0, n_brain - 0.38, "dental", transform=a_mech.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=6.5, color=INK2)
    a_mech.text(1.0, n_brain - 0.62, "brain MRI", transform=a_mech.get_yaxis_transform(),
                ha="right", va="top", fontsize=6.5, color=INK2)
    h = [plt.Line2D([], [], ls="none", markeredgecolor="white", **pop_style[p]) for p in ("internal", "external")]
    a_mech.legend(h, ["internal test", "external test"], loc="lower left",
                  bbox_to_anchor=(0.0, 1.10), ncol=2, borderaxespad=0)

    # (c, d) dental referral at fixed workload, M3
    for ax, pop, title in ((a_r1, "internal", "Referral, internal"),
                           (a_r2, "external_E0", "Referral, BRAR")):
        tab = [r for r in ref if r["model"] == "M3_dldl_adaptive" and r["population"] == pop]
        loads = sorted({float(r["workload"]) for r in tab})
        nb = nbig[pop]
        for rank, color, ls, mk, lab in (("oracle", INK2, (0, (1, 1.5)), "", r"Oracle (true $|e|$)"),
                                         ("age_only", C["age_only"], "-", "o", "Age scale"),
                                         ("age+u", C["u"], "--", "s", "Age + uncertainty"),
                                         ("random", "#b3b3b3", "-.", "", "Random")):
            if rank == "random":                       # expected capture of a random ranking
                pts = [(w, w) for w in loads]
            else:                                      # seed mean, referral.csv holds percent
                pts = [(w, np.mean([float(r[rank]) for r in tab if float(r["workload"]) == w]) / 100)
                       for w in loads]
            ax.plot([100 * p[0] for p in pts], [100 * p[1] for p in pts], ls=ls, marker=mk or None,
                    color=color, markeredgecolor="white", markeredgewidth=0.5, markersize=4.2,
                    lw=1.2 if rank in ("oracle", "random") else 1.5,
                    label=lab)
        ax.set_title(f"{title} ({nb})", loc="left")
        ax.set_xticks([10, 20, 30])
        ax.set_xlim(8, 32)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Workload (%)")
    a_r1.set_ylabel("Large errors captured (%)")
    a_r1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=2, handlelength=2.2, columnspacing=1.6,
                borderaxespad=0)
    plt.setp(a_r2.get_yticklabels(), visible=False)
    for a, letter in ((a_mech, "a"), (a_orc, "b"), (a_r1, "c"), (a_r2, "d")):
        S.panel_label(a, letter, x=-0.75 if a is a_mech else (-0.3 if a is a_r1 else -0.2), y=1.03)
    save(fig, "fig5_replication_referral")


if __name__ == "__main__":
    S.apply()
    fig4()
    fig5()
    print("wrote", HERE)
