"""Error rate and power of the rotated bootstrap rule at the sample sizes of the paper (exploratory).

Simulates studies whose age + uncertainty scale narrows intervals by a known amount, applies the
five-fold rotation and its percentile bootstrap exactly as on the real data, and counts decisions:

  excluded     the lower bound lies above minus the margin
  established  the upper bound lies at or below -5% and coverage is at least 87.5%

Designs: dental refits (259 tune, 781 rotated, 5 heads) and brain MRI (319 tune, 1,012 rotated, 3 heads).
The generator is homoscedastic in age and its signal is monotone in the uncertainty feature, so the
results describe the rule itself and not every way in which uncertainty could be informative.

    python analysis/rotation_validation.py [--studies 400] [--jobs 4]
Writes result/analysis/rotation_validation.csv
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest

from power_planning import generate, population
from rotation import evaluate

DESIGNS = {"Dental": (259, 781, 0.9511131737322321, 1 - 0.05 / 5),
           "MRI": (319, 1012, 0.9247598659830988, 1 - 0.05 / 3)}
NARROWING = (0, 2.5, 5, 10, 15)
MARGINS = (2.5, 5, 10)
DRAWS, BATCH = 1024, 32


def study(job):
    n, m, rho, level, s, seed = job
    rng = np.random.default_rng([777, n, int(s * 1e5), seed])
    folds = np.array_split(np.arange(m), 5)
    p, e, z = generate(rng, n + m, rho, s)
    data = (p, e, np.broadcast_to(z, p.shape))
    delta, coverage = evaluate(data, np.arange(n)[None], n + np.arange(m)[None], folds)
    draws = []
    for _ in range(DRAWS // BATCH):
        tune = rng.integers(n, size=(BATCH, n))
        pool = np.empty((BATCH, m), int)
        for fold in folds:
            pool[:, fold] = n + rng.choice(fold, size=(BATCH, len(fold)))
        draws.extend(evaluate(data, tune, pool, folds)[0])
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return delta.item(), coverage.item(), lo, hi


def rate(event):
    ci = binomtest(int(event.sum()), len(event)).proportion_ci(method="wilson")
    return event.mean(), ci.low, ci.high


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--studies", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    path = Path(__file__).resolve().parents[1] / "result" / "analysis" / "rotation_validation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for task, (n, m, rho, level) in DESIGNS.items():
            for target in NARROWING:
                s = brentq(lambda x: population(x) - target, 0, 1.2) if target else 0.0
                jobs = [(n, m, rho, level, s, k) for k in range(args.studies)]
                d, c, lo, hi = np.array(list(pool.map(study, jobs, chunksize=10))).T
                row = dict(task=task, tune=n, pool=m, level=level, studies=args.studies, narrowing=target,
                           mean_delta=d.mean(), sd_delta=d.std())
                events = {"established": (hi <= -5) & (c >= 0.875),
                          "ci_covers_truth": (lo <= -target) & (hi >= -target),
                          **{f"excluded_{k:g}": lo > -k for k in MARGINS}}
                for name, event in events.items():
                    row[name], row[name + "_lo"], row[name + "_hi"] = rate(event)
                rows.append(row)
                print(task, target, {k: round(row[k], 3) for k in events}, flush=True)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
