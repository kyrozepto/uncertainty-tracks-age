"""Build F0087 Fig. 1 from the archived images and frozen seed-42 predictions.

Run python figures/make_fig1.py from manuscript-f0087 in the research tree.
The shared Fig. 1 PDF contains the original BRAR panoramic radiograph (Xia
et al., CC BY 4.0) and OpenBHB grey-matter slice. Reuse the embedded pixels
without resampling or re-windowing the source scans.
"""
from pathlib import Path
import sys

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "analysis")]
import ieee_style as style
from sensitivity import A, WS, dental

plt = style.plt
CASE = "patient_image_000150_602e20ca.jpg"
STEM = "fig1_audit_roles"
W, H = 514, 170  # dimensions in PDF points at the manuscript text width
INK, GREY, LIGHT = "#172839", "#425568", "#d6dee4"
BLUE, RUST, TEAL = "#155da8", "#b3460b", "#00766e"


def example():
    run = dental.load("M3_dldl_adaptive", 42, WS / "result/nb19/s1/s1/preds")
    tune, populations = dental.populations(run)
    cal, brar = populations["external_E0"]  # source calibration
    test = run["test"]
    assert (len(tune["a"]), len(cal["a"]), len(test["a"])) == (260, 260, 521)
    case = A.subset(brar, brar["id"] == CASE)
    scales = A.fit_scales(tune, "s")
    intervals = A.intervals(scales, cal, case, 0.1)
    mean, sd, age = (case[key].item() for key in ("a_hat", "s", "a"))
    z = scales.z(sd, mean)
    with np.load(WS / "result/tmi_figs/dental_dists.npz") as d:
        k = list(d["ids"]).index(CASE)
        np.testing.assert_allclose([mean, sd, age, z], [d[key][k] for key in ("a_hat", "s", "a", "z")])
        return mean, sd, age, z, d["centers"], d["probs"][k], test, scales, intervals


def axes(fig, left, top, width, height):
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])


def label(fig, x, y, text, size=8, color=INK, align="left", bold=False):
    fig.text(x / W, 1 - y / H, text, color=color, fontsize=size,
             ha=align, va="center", weight="bold" if bold else "normal")


def prediction(fig, mean, sd, centers, probs):
    label(fig, 54, 20, "Panoramic radiograph", align="center")
    label(fig, 134, 20, "Brain MRI", align="center")
    with fitz.open(PLAN / "figures" / (STEM + ".pdf")) as doc:
        images = {item[2]: item[0] for item in doc[0].get_images()}
        for width, x in [(480, 2), (205, 112)]:
            pix = fitz.Pixmap(fitz.csRGB, fitz.Pixmap(doc, images[width]))
            pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, width, 3)
            ax = axes(fig, x, 28, 52 * width / pix.height, 52)
            ax.imshow(pixels, interpolation="none")
            ax.set_axis_off()

    ax = axes(fig, 28, 93, 126, 51)
    keep = (centers >= 10) & (centers <= 50)
    ax.fill_between(centers[keep], 100 * probs[keep], step="mid", color="#526f87", lw=0)
    ax.set(xlim=(10, 50), ylim=(0, 5.2), xticks=[10, 20, 30, 40, 50],
           yticks=[0, 2, 4], ylabel="Probability (%)", xlabel="Age bin (years)")
    ax.grid(False)
    ax.axvline(mean, lw=2, color="white")
    ax.axvline(mean, lw=1, color=TEAL)
    ax.scatter(mean, 5.2, marker="D", s=20, color=TEAL, ec="white", lw=0.6, clip_on=False, zorder=5)
    ax.text(17, 4.2, r"Mean $\hat a$" + f"\n{mean:.1f} y", color=TEAL, ha="center", va="center")
    ax.text(43.5, 4.2, "SD $u$" + f"\n{sd:.1f} y", color=INK, ha="center", va="center")


def residuals(fig, mean, sd, z, test, scales):
    x, u = test["a_hat"], test["s"]
    top = axes(fig, 202, 28, 132, 52)
    bottom = axes(fig, 202, 93, 132, 51)
    for ax, y, value in [(top, np.log(u), np.log(sd)), (bottom, scales.z(u, x), z)]:
        ax.scatter(x, y, color="#526f87", alpha=0.55, s=4.5, lw=0)
        ax.scatter(mean, value, color=TEAL, marker="D", s=26, lw=0.8, ec="white", zorder=5)
        ax.set(xlim=(0, 82), xticks=[0, 20, 40, 60, 80])
    top.legend(["Internal test ($n$ = 521)", "BRAR case"], loc="lower center",
               bbox_to_anchor=(0.45, 1), ncol=2, handletextpad=0.25, columnspacing=1.0,
               handlelength=1, borderaxespad=0, fontsize=7.5)
    gx = np.linspace(x.min(), x.max(), 201)
    top.plot(gx, np.polyval(scales.uco, gx), color=INK, lw=1.3, ls=(0, (4, 1.6)))
    top.set(ylim=(0.9, 1.9), yticks=[1, 1.4, 1.8], ylabel=r"Log spread $\ln u$")
    top.tick_params(labelbottom=False)
    top.annotate(r"Age trend $h(\hat a)$", xy=(52, np.polyval(scales.uco, 52) - 0.055),
                 xytext=(57, 1.21), ha="center", color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    bottom.axhline(0, lw=0.8, color=INK, ls=(0, (4, 1.6)), zorder=0.8)
    bottom.set(ylim=(-3, 8.5), yticks=[-2, 0, 4, 8], ylabel="Residual $z$",
               xlabel=r"Predicted age $\hat a$ (years)")
    bottom.annotate(f"$z$ = {z:+.2f}", xy=(mean, z), xytext=(44, 5.25),
                    color=TEAL, weight="bold", arrowprops=dict(arrowstyle="-",
                    color=TEAL, lw=0.8, shrinkB=3.5))


def comparison(fig, mean, age, intervals):
    ax = axes(fig, 358, 28, 150, 116)
    ax.set(xlim=(22, 38), ylim=(116, 0), xticks=[22, 26, 30, 34, 38],
           yticks=[], xlabel="Age (years)")
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    # Leave a clear band for the second row's labels.
    ax.vlines([age, age], [29, 75], [59, 116], lw=0.9, ls=(0, (3, 2)), color=INK)
    ax.vlines(mean, 29, 86, lw=0.9, ls=(0, (2, 2)), color=TEAL)
    for name, title, color, y in [("age_only", "Age scale", BLUE, 29),
                                  ("age+u", "Age + uncertainty", RUST, 86)]:
        half = intervals[name]["half"].item()
        edges = np.array([mean - half, mean + half])
        for x, t, ha in [(22, title, "left"), (38, f"Width {2*half:.1f} y", "right")]:
            ax.text(x, y-19, t, weight="bold", color=color, ha=ha, va="center")
        ax.hlines(y, *edges, color=color, lw=2.8)
        ax.vlines(edges, y-5, y+5, color=color, lw=1.25)
        for edge in edges:
            ax.text(edge, y+12, f"{edge:.1f}", color=color, ha="center", va="center")
        ax.scatter(mean, y, marker="D", s=32, color=TEAL, ec="white", lw=0.8, zorder=5)
    ax.scatter(age, 116, marker="^", s=27, lw=0, color=INK, clip_on=False, zorder=5)
    for x, marker, color, title in [(363, "D", TEAL, f"Predicted {mean:.1f} y"),
                                    (466, "^", INK, f"True {age:.0f} y")]:
        fig.add_artist(plt.Line2D([x/W], [1-20/H], marker=marker, markersize=4.8,
                                  markeredgewidth=0, color=color))
        label(fig, x+7, 20, title, 7.5, color)


def main():
    style.apply()
    plt.rcParams.update({"axes.grid.axis": "y", "grid.color": "#dce3e8",
                         "axes.edgecolor": GREY, "axes.labelpad": 2,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "xtick.major.pad": 2, "ytick.major.pad": 2,
                         "savefig.bbox": None, "savefig.pad_inches": 0})
    fig = plt.figure(figsize=(W/72, H/72))
    for x in (165, 345):
        fig.add_artist(plt.Line2D([x/W]*2, [0.02, 0.99], color=LIGHT, lw=0.6))
    for x, title in [(2, "(a)  Fixed age predictor"), (174, "(b)  Age trend and residual"),
                     (354, "(c)  90% prediction intervals")]:
        label(fig, x, 6, title, 9.5, bold=True)
    mean, sd, age, z, centers, probs, test, scales, intervals = example()
    prediction(fig, mean, sd, centers, probs)
    residuals(fig, mean, sd, z, test, scales)
    comparison(fig, mean, age, intervals)
    style.save(fig, STEM, HERE)


if __name__ == "__main__":
    main()
