"""TMI Figure 3: error and head spread against predicted age, dental and brain MRI.

CPU only, from saved predictions; no training and no new decision statistic.

Inputs
  result/nb17/b1_unc/b1_unc/preds/M3_dldl_adaptive_{val,test}.npz   (dental, Protocol A, seed 42)
  result/nb18/d2_core/D2_dldl_s42/predictions_{tune,internal_test}.csv
                                                                    (brain MRI, F0048, seed 42)
The age curve g (quadratic in predicted age, floor 0.5 y) and the quadratic of log u on predicted
age are fitted on the tune role exactly as in ``panocnn/d2/analysis.py``: dental tune is the
SHA-256 half of val used in result/nb17/tmi_cpu (seed 20261206), brain tune is the F0048 tune role.
Points are internal test cases. Orange marks the quarter of cases with the largest |e| / g(a_hat),
i.e. errors that are large *for their predicted age*. If u carried case-level information beyond
age, those points would sit above the age curve of log u in panels (b) and (d). Large markers
summarise six equal-count groups of predicted age: the median error with its quartiles in (a) and
(c), and the median log spread of marked and of other cases in (b) and (d).

    python make_fig3.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import ieee_style as S

plt = S.plt
HERE = Path(__file__).resolve().parent
WS = HERE.parent
DPRED = WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds"
BRUN = WS / "result" / "nb18" / "d2_core" / "D2_dldl_s42"
SPLIT_SEED = 20261206


def half_mask(ids: np.ndarray, seed: int = SPLIT_SEED) -> np.ndarray:
    keys = np.array([hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in ids])
    m = np.zeros(len(ids), bool)
    m[np.argsort(keys, kind="stable")[: len(ids) // 2]] = True
    return m


def dental(role: str) -> dict:
    z = np.load(DPRED / f"M3_dldl_adaptive_{role}.npz")
    return {"id": z["ids"].astype(str), "a": z["age"].astype(float),
            "a_hat": z["a_hat"].astype(float), "u": z["s"].astype(float)}


def brain(role: str) -> dict:
    with open(BRUN / f"predictions_{role}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {"id": np.array([r["id"] for r in rows]),
            **{k: np.array([float(r[c]) for r in rows]) for k, c in
               (("a", "a"), ("a_hat", "a_hat"), ("u", "spread"))}}


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)  # noqa: E731
    return float(np.corrcoef(res(rx, rz), res(ry, rz))[0, 1])


def task(tune: dict, test: dict) -> dict:
    e_t = np.abs(tune["a_hat"] - tune["a"])
    g_co = np.polyfit(tune["a_hat"], e_t, 2)
    u_co = np.polyfit(tune["a_hat"], np.log(tune["u"]), 2)
    g = lambda x: np.maximum(np.polyval(g_co, x), 0.5)  # noqa: E731
    e = np.abs(test["a_hat"] - test["a"])
    lu = np.log(test["u"])
    ratio = e / g(test["a_hat"])
    hi = ratio >= np.quantile(ratio, 0.75)
    fitted = np.polyval(np.polyfit(test["a_hat"], lu, 2), test["a_hat"])
    r2 = 1 - np.var(lu - fitted) / np.var(lu)
    # Mean residual of log u (about the tune curve) in the large-ratio quarter vs the rest
    res = lu - np.polyval(u_co, test["a_hat"])
    return dict(a_hat=test["a_hat"], e=e, lu=lu, hi=hi, g=g, u_co=u_co, r2=r2,
                prho=partial_spearman(e, lu, test["a_hat"]),
                dres=float(res[hi].mean() - res[~hi].mean()), n=len(e))


def main() -> None:
    S.apply()
    dv = dental("val")
    m = half_mask(dv["id"])
    D = task({k: v[m] for k, v in dv.items()}, dental("test"))
    B = task(brain("tune"), brain("internal_test"))

    fig, ax = plt.subplots(1, 4, figsize=(S.TWO_COL, 2.05))
    for j, (T, name, ulab) in enumerate(((D, "Dental, adaptive-width head", r"Log spread $\ln s$"),
                                         (B, "Brain MRI, fixed-width DLDL head", r"Log spread $\ln s$"))):
        a0, a1 = ax[2 * j], ax[2 * j + 1]
        xs = np.linspace(T["a_hat"].min(), T["a_hat"].max(), 200)
        for k, (yy, axx) in enumerate(((T["e"], a0), (T["lu"], a1))):
            axx.scatter(T["a_hat"][~T["hi"]], yy[~T["hi"]], s=2.2, color=S.NEUTRAL, alpha=0.3,
                        linewidths=0, rasterized=True, label="Other cases")
            axx.scatter(T["a_hat"][T["hi"]], yy[T["hi"]], s=3.2, color=S.ORANGE, alpha=0.4,
                        marker="^", linewidths=0, rasterized=True,
                        label=r"Top quarter of $|e|/g(\hat a)$")
        edges = np.quantile(T["a_hat"], np.linspace(0, 1, 7)[1:-1])
        group = np.digitize(T["a_hat"], edges)
        for i in range(6):
            m = group == i
            x = np.median(T["a_hat"][m])
            q1, q2, q3 = np.quantile(T["e"][m], (0.25, 0.5, 0.75))
            a0.plot([x, x], [q1, q3], color=S.INK, lw=0.9, zorder=4)
            a0.plot(x, q2, "D", color="white", markeredgecolor=S.INK, markeredgewidth=0.8, markersize=3.4,
                    zorder=5, label="Median by predicted age" if i == 0 else None)
            for mask, mk, color in ((m & ~T["hi"], "o", "#8a8a8a"), (m & T["hi"], "^", S.ORANGE)):
                a1.plot(np.median(T["a_hat"][mask]), np.median(T["lu"][mask]), mk, color=color,
                        markeredgecolor=S.INK, markeredgewidth=0.7, markersize=4.4, zorder=5)
        a0.plot(xs, T["g"](xs), color=S.BLUE, lw=1.4, label=r"Age curve $g(\hat a)$")
        a1.plot(xs, np.polyval(T["u_co"], xs), color=S.BLUE, lw=1.4, ls="--",
                label="Quadratic in $\\hat a$")
        a0.set_ylabel("Absolute error (y)")
        a1.set_ylabel(ulab)
        for axx in (a0, a1):
            axx.set_xlabel("Predicted age $\\hat a$ (y)")
        a0.set_ylim(0, np.quantile(T["e"], 0.995) * 1.05)
        a1.text(0.97, 0.04,
                f"$R^2$ = {T['r2']:.2f}\npartial $\\rho$ = {T['prho']:+.2f}\n"
                f"$\\Delta$res = {T['dres']:+.2f}",
                transform=a1.transAxes, ha="right", va="bottom", fontsize=6.5, color=S.INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=S.GRID, lw=0.5))
        S.panel_label(a0, "abcd"[2 * j], x=-0.3, y=1.02)
        S.panel_label(a1, "abcd"[2 * j + 1], x=-0.3, y=1.02)
        print(f"{name}: n={T['n']} R2={T['r2']:.3f} partial={T['prho']:+.3f} dres={T['dres']:+.3f}")
    h, lab = ax[0].get_legend_handles_labels()
    h2, lab2 = ax[1].get_legend_handles_labels()
    fig.legend(h + h2[-1:], lab + lab2[-1:], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1),
               markerscale=1.8, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.93))
    for j, name in enumerate(("Dental radiographs, adaptive-width head (internal test, n = 521)",
                              "Brain MRI, fixed-width DLDL head (internal test, n = 362)")):
        l, r = ax[2 * j].get_position(), ax[2 * j + 1].get_position()
        fig.text((l.x0 + r.x1) / 2, 0.985, name, ha="center", va="top", fontsize=8, color=S.INK)
    S.save(fig, "fig3_age_error_spread", HERE)


if __name__ == "__main__":
    main()
