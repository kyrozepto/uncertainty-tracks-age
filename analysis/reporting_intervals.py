"""Confidence intervals for descriptive results that the registered analyses report as points.

  mechanism   R2 of ln u on predicted age and partial Spearman of |e| and u (Table III)
  bands       coverage and mean width by true-age band (Fig. 4)
  threshold   decisions at the 18-year threshold by the dental refits, with counts

All intervals are pointwise 95% percentile bootstrap intervals. Cases are resampled with shared indices
across seeds. For bands and threshold the tune and calibration sets are resampled too and the scales and
conformal quantile are refitted.

    python analysis/reporting_intervals.py [--boot 2000]
Writes result/analysis/{mechanism_ci,bands_ci,threshold_ci}.csv
"""
import argparse
import csv

import numpy as np

import revision_checks as REV
from flexible_audit import BETA_RUNS, BRAIN, DENTAL
from sensitivity import dental as MAIN
from sensitivity import WS

A = REV.A
OUT = REV.ROOT / "result" / "analysis"
EDGES = {"<20": (0, 20), "20-30": (20, 30), "30-40": (30, 40), "40-50": (40, 50), "50-60": (50, 60), "60+": (60, 200)}
SCALES = ("abs", "age_only", "u")


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bounds(draws):
    return np.nanpercentile(np.asarray(draws, float), [2.5, 97.5], axis=0)


def triples(task, head, pop):
    if task == "Dental":
        return REV.iso_triples(head, pop), "s"
    REV.BRAIN_RUNS = BETA_RUNS if head == "laplace_beta" else REV.ROOT / "result" / "nb18" / "d2_core"
    return REV.brain_triples(head, pop), BRAIN[head][1]


def mechanism(n_boot, rng):
    rows = []
    for task, heads in (("Dental", DENTAL), ("MRI", BRAIN), ("Dental", ("M3_sigma",))):
        for head in heads:
            for pop in ("internal", "external_E0"):
                tr, feature = triples(task, head.removesuffix("_sigma"), pop)
                feature = "sigma" if head.endswith("_sigma") else feature

                def stat(index=None):
                    tables = [e if index is None else A.subset(e, index) for _, _, e in tr]
                    r2, rho = [], []
                    for t in tables:
                        y, x = np.log(np.maximum(t[feature], 1e-6)), t["a_hat"]
                        r2.append(1 - np.var(y - np.polyval(np.polyfit(x, y, 2), x)) / np.var(y))
                        rho.append(A.partial_spearman(np.abs(t["a_hat"] - t["a"]), t[feature], t["a_hat"]))
                    return np.mean(r2), np.mean(rho)

                n = len(tr[0][2]["a"])
                point = stat()
                lo, hi = bounds([stat(rng.integers(n, size=n)) for _ in range(n_boot)])
                rows.append(dict(task=task, head=head, population=pop, n=n, r2=point[0], r2_lo=lo[0], r2_hi=hi[0],
                                 partial=point[1], partial_lo=lo[1], partial_hi=hi[1]))
                print(task, head, pop, *np.round([point[0], lo[0], hi[0], point[1], lo[1], hi[1]], 2), flush=True)
    write("mechanism_ci.csv", rows)


def main_dental(pop):
    out = []
    for seed in MAIN.SEEDS:
        tune, pops = MAIN.populations(MAIN.load("M3_dldl_adaptive", seed, WS / "result/nb19/s1/s1/preds"))
        out.append((tune, *pops[pop]))
    return out


def bands(n_boot, rng):
    rows = []
    for panel, tr, feature in (("dental_internal", main_dental("internal"), "s"),
                               ("dental_external", main_dental("external_E0"), "s"),
                               ("brain_internal", triples("MRI", "dldl", "internal")[0], "spread")):
        age = tr[0][2]["a"]

        def evaluate(it, ic):
            cover, width = [], []
            for t, c, e in tr:
                iv = A.intervals(A.fit_scales(A.subset(t, it), feature), A.subset(c, ic), e, 0.10)
                cover.append([iv[s]["cover"] for s in SCALES])
                width.append([2 * iv[s]["half"] for s in SCALES])
            return np.mean(cover, 0), np.mean(np.broadcast_arrays(*width), 0)

        nt, nc = len(tr[0][0]["a"]), len(tr[0][1]["a"])
        point = evaluate(np.arange(nt), np.arange(nc))
        members = {b: np.flatnonzero((age >= lo) & (age < hi)) for b, (lo, hi) in EDGES.items()}
        members = {b: m for b, m in members.items() if len(m) >= 15}
        draws = {b: [] for b in members}
        for _ in range(n_boot):
            cover, width = evaluate(rng.integers(nt, size=nt), rng.integers(nc, size=nc))
            for b, m in members.items():
                i = m[rng.integers(len(m), size=len(m))]
                draws[b].append(np.concatenate([cover[:, i].mean(1), width[:, i].mean(1)]))
        for b, m in members.items():
            lo, hi = bounds(draws[b])
            for k, s in enumerate(SCALES):
                rows.append(dict(panel=panel, scale=s, band=b, n=len(m),
                                 coverage=point[0][k, m].mean(), coverage_lo=lo[k], coverage_hi=hi[k],
                                 mean_width=point[1][k, m].mean(), width_lo=lo[k + 3], width_hi=hi[k + 3]))
        print(panel, "done", flush=True)
    write("bands_ci.csv", rows)


def threshold(n_boot, rng):
    rows = []
    for head in DENTAL:
        tr = REV.iso_triples(head, "internal")
        nt, nc, ne = (len(x["a"]) for x in tr[0])
        age = tr[0][2]["a"]

        def decide(it, ic):
            out = []
            for t, c, e in tr:
                iv = A.intervals(A.fit_scales(A.subset(t, it), "s"), A.subset(c, ic), e, 0.10)
                for s in ("age_only", "age+u"):
                    lo, hi = e["a_hat"] - iv[s]["half"], e["a_hat"] + iv[s]["half"]
                    out.append([lo >= 18, hi < 18])
            return np.array(out).reshape(len(tr), 2, 2, ne)        # seed, scale, decision, case

        def shares(d, i):
            a = age[i]
            minor, near = a < 18, (a >= 14) & (a <= 22)
            undecided = ~d.any(axis=2)[..., i]
            return np.stack([d[:, :, 0][..., i][..., minor].mean((0, 2)), d[:, :, 1][..., i][..., ~minor].mean((0, 2)),
                             undecided[..., near].mean((0, 2)), undecided.mean((0, 2))])

        full = np.arange(ne)
        d = decide(np.arange(nt), np.arange(nc))
        point = shares(d, full)
        draws = [shares(decide(rng.integers(nt, size=nt), rng.integers(nc, size=nc)), rng.integers(ne, size=ne))
                 for _ in range(n_boot)]
        lo, hi = bounds(draws)
        dlo, dhi = bounds([x[:, 1] - x[:, 0] for x in draws])
        minor = age < 18
        for k, s in enumerate(("age_only", "age+u")):
            row = dict(head=DENTAL[head], scale=s, n_minor=minor.sum(), n_adult=(~minor).sum(),
                       n_14_22=((age >= 14) & (age <= 22)).sum(),
                       minors_called_adult=";".join(map(str, d[:, k, 0][:, minor].sum(1))),
                       adults_called_minor=";".join(map(str, d[:, k, 1][:, ~minor].sum(1))),
                       point_minors_called_adult=";".join(str(int((e["a_hat"][minor] >= 18).sum())) for _, _, e in tr),
                       point_adults_called_minor=";".join(str(int((e["a_hat"][~minor] < 18).sum())) for _, _, e in tr))
            for j, name in enumerate(("minor_error", "adult_error", "undecided_14_22", "undecided_all")):
                row.update({name: point[j, k], name + "_lo": lo[j, k], name + "_hi": hi[j, k]})
            row.update(undecided_change=point[2, 1] - point[2, 0], undecided_change_lo=dlo[2], undecided_change_hi=dhi[2])
            rows.append(row)
            print({k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    write("threshold_ci.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    for i, f in enumerate((mechanism, bands, threshold)):
        f(args.boot, np.random.default_rng([A.BOOT_SEED, i]))
