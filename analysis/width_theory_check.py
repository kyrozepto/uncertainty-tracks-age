"""How far do the trained adaptive-width heads meet the assumptions of the residual-blindness result? (exploratory)

For each internal test image: distance of the predicted distribution p from a Gaussian with the same mean
and SD, the three parts of the KL width gradient (spread term, residual term, remainder from non-Gaussian
p and the grid), the width that minimises KL(q(sigma) || p) for that image on [0.5, 5] years, and the
partial Spearman correlation of that width and of the learned width with |error| given predicted age.

    python analysis/width_theory_check.py
Writes result/analysis/width_theory_check.csv
"""
import csv

import numpy as np
from scipy.optimize import minimize_scalar

import revision_checks as REV

A = REV.A
BOUNDS = (0.5, 5.0)


def target(c, a, sigma):
    log_q = -((c - a) ** 2) / (2 * sigma**2)
    q = np.exp(log_q - log_q.max())
    return q / q.sum()


def check(c, p, a, learned):
    p = np.maximum(np.asarray(p, float), 1e-30)
    p /= p.sum(1, keepdims=True)
    mean = p @ c
    s = np.sqrt((p * (c - mean[:, None]) ** 2).sum(1))
    best, tv, total, residual, rest = np.empty((5, len(a)))
    for i in range(len(a)):
        log_p, d = np.log(p[i]), c - a[i]
        q = target(c, a[i], learned[i])

        def cov(x, y):
            return (q * x * y).sum() - (q * x).sum() * (q * y).sum()

        def kl(sigma):
            t = target(c, a[i], sigma)
            return (t * (np.log(np.maximum(t, 1e-300)) - log_p)).sum()

        k = 1 / learned[i] ** 3
        total[i] = k * cov(d**2, -(d**2) / (2 * learned[i] ** 2) - log_p)
        spread = k * (1 / (2 * s[i] ** 2) - 1 / (2 * learned[i] ** 2)) * cov(d**2, d**2)
        residual[i] = k * (a[i] - mean[i]) / s[i] ** 2 * cov(d**2, d)
        rest[i] = total[i] - spread - residual[i]
        tv[i] = 0.5 * np.abs(target(c, mean[i], max(s[i], 0.3)) - p[i]).sum()
        best[i] = minimize_scalar(kl, bounds=BOUNDS, method="bounded").x
    e = np.abs(a - mean)
    constant = learned.std() < 1e-3
    return dict(n=len(a), s_median=np.median(s), s_min=s.min(), share_s_above_bound=(s >= BOUNDS[1]).mean(),
                learned_min=learned.min(), learned_max=learned.max(), share_at_bound=(learned >= 0.99 * BOUNDS[1]).mean(),
                tv_median=np.median(tv), tv_p90=np.quantile(tv, 0.9), grad_total=np.median(np.abs(total)),
                grad_residual=np.median(np.abs(residual)), grad_non_gaussian=np.median(np.abs(rest)),
                partial_best_width=np.nan if best.std() < 1e-3 else A.partial_spearman(e, best, mean),
                share_best_at_bound=(best >= 0.99 * BOUNDS[1]).mean(),
                partial_learned_width=np.nan if constant else A.partial_spearman(e, learned, mean))


def main():
    rows = []
    for seed in REV.SEEDS:
        z = np.load(REV.ISO_PREDS / f"ISO_M3_s{seed}_test.npz")
        rows.append(dict(task="Dental", seed=seed, **check(z["centers"].astype(float), z["probs"], z["age"].astype(float),
                                                           z["sigma"].astype(float))))
    for seed in REV.SEEDS:
        run = REV.BRAIN_RUNS / f"D2_adaptive_s{seed}"
        z = np.load(run / "predictions_internal_test.npz")
        t = A.read_role(run, "internal_test")
        np.testing.assert_array_equal(z["ids"].astype(str), t["id"].astype(str))
        rows.append(dict(task="MRI", seed=seed, **check(np.linspace(0, 100, z["probs"].shape[1]), z["probs"], t["a"], t["sigma"])))
    path = REV.ROOT / "result" / "analysis" / "width_theory_check.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
