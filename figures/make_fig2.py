"""TMI Figure 2, one-row revision layout: population optimum and the two simulation panels.

Reuses the panel functions of ../../figures/make_fig2.py (inputs result/nb12, no new computation).
Panel (a) of the original layout (sigma* against the residual) is dropped; the text states the result.

    python make_fig2_row.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig2_panels as F  # noqa: E402
import ieee_style as S  # noqa: E402


def main() -> None:
    S.apply()
    fig, ax = S.plt.subplots(1, 3, figsize=(S.TWO_COL, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for fn, a, letter in ((F.panel_b, ax[0], "a"), (F.panel_c, ax[1], "b"), (F.panel_d, ax[2], "c")):
        fn(a)
        S.panel_label(a, letter, x=-0.16, y=1.04)
    # (a): short band label clear of the markers, compact legend
    for txt in list(ax[0].texts):
        if "trained widths" in txt.get_text():
            txt.remove()
    ax[0].text(5.95, 5.95, "trained range", fontsize=6.5, color=S.INK2, va="top", ha="right")
    ax[0].legend(loc="lower right", fontsize=6.5, handlelength=1.8, borderaxespad=0.2)
    ax[0].set_title(r"Population optimum ($\lambda$=0.05, $\sigma_0$=2 y)", loc="left")
    ax[0].set_xlabel(r"Conditional SD $\sqrt{V(x)}$ (y)")
    # (b), (c): one shared legend above the panels
    for a in ax[1:]:
        if a.get_legend():
            a.get_legend().remove()
    ax[2].set_xticklabels(["constant", "age", "visible", "hidden"])
    ax[2].set_title("All scenarios (bar = mean)", loc="left")
    lo = min(ax[1].get_ylim()[0], ax[2].get_ylim()[0])
    hi = max(ax[1].get_ylim()[1], ax[2].get_ylim()[1])
    for a in ax[1:]:
        a.set_ylim(lo, hi)
    h = [S.plt.Line2D([], [], ls=ls, marker=mk, color=color, markersize=4, markeredgecolor="white",
                      markeredgewidth=0.3) for _k, _m, color, mk, ls, _l in F.CANDS]
    h.append(S.plt.Line2D([], [], color=S.NEUTRAL, ls=(0, (1, 1.5)), lw=1.4))
    fig.legend(h, [lab for *_, lab in F.CANDS] + ["Oracle (posterior SD), range shaded"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.62, 1.0), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
    S.save(fig, "fig2_mechanism", HERE)
    print("wrote", HERE / "fig2_mechanism.pdf")


if __name__ == "__main__":
    main()
