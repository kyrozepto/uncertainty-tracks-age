"""Does uncertainty add to predicted age when both interval procedures are flexible? (exploratory)

The registered audit lets uncertainty act through one slope on a quadratic age curve. Here each
procedure is fitted twice on the same cases with the same settings, once from predicted age alone and
once from predicted age and the uncertainty feature u:

  quadratic_slope  registered scales (quadratic g and h, one slope)
  spline_slope     restricted cubic splines for g and h, one slope
  additive_qr      90% quantile regression of ln|e| on splines of predicted age and of residual ln u
  interaction_qr   as additive_qr, with the residual also multiplied by predicted age and its square
  boosted_trees    90% quantile gradient boosting on predicted age, or on predicted age and ln u
  asymmetric_cqr   5% and 95% quantile regressions of the signed error on the same splines
  mondrian         six groups: six predicted-age bins, or three age bins split by u within the bin

Cross-fitting: the images unseen by network training and selection are split into five folds. Each fold
is evaluated with a scale fitted on the tune set and two other folds and calibrated on the last two, so
no case takes part in its own scale or quantile. External cases use the five source-calibrated
procedures and their results are averaged. Outcomes are mean width, coverage and the 90% interval score,
width + 20 * (distance outside the interval), which is proper and rewards width only where it is needed.

Also reports, per head, the raw scale u and the scale exp(h(a_hat)), the age trend of u itself.

    python analysis/flexible_audit.py [--boot 1000] [--tree-boot 100] [--jobs 6]
    python analysis/flexible_audit.py --matched          external sets, both scales at equal coverage
    python analysis/flexible_audit.py --control          simulated signals, no study data
Writes result/analysis/flexible_audit.csv, flexible_matched.csv or flexible_control.csv

Under source calibration a scale can gain on an external set merely by being wider where coverage is low.
--matched removes that: each scale gets its own quantile on the external set, so both reach the same
coverage and a difference can only come from which cases are given width.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import revision_checks as REV
from sensitivity import spline_basis

A = REV.A
OUT = REV.ROOT / "result" / "analysis"
ALPHA = 0.10
DENTAL = {"M2": "DLDL fixed", "M3": "DLDL adaptive", "CORAL": "CORAL", "DEX": "DEX", "LAPLACE": "Laplace e2e"}
BRAIN = {"dldl": ("DLDL fixed", "spread"), "adaptive": ("DLDL adaptive", "spread"),
         "laplace": ("Laplace SG", "scale"), "laplace_beta": ("Laplace beta-NLL", "scale")}
BETA_RUNS = REV.ROOT / "result" / "nb23" / "d2_beta" / "d2_core"
AHAT, AGE, LNU = 0, 1, 2


# ------------------------------------------------------------------------------------------- data
def cases(task: str, head: str) -> list[np.ndarray]:
    """[tune, calibration, internal test, external test], each (seed, case, [a_hat, age, ln u])."""
    if task == "Dental":
        feature = "s"
        pops = {p: REV.iso_triples(head, p) for p in ("internal", "external_E0")}
    else:
        feature = BRAIN[head][1]
        REV.BRAIN_RUNS = BETA_RUNS if head == "laplace_beta" else REV.ROOT / "result" / "nb18" / "d2_core"
        pops = {p: REV.brain_triples(head, p) for p in ("internal", "external_E0")}
    roles = [[t for t, _, _ in pops["internal"]], [c for _, c, _ in pops["internal"]],
             [e for _, _, e in pops["internal"]], [e for _, _, e in pops["external_E0"]]]
    out = []
    for tables in roles:
        for t in tables[1:]:
            np.testing.assert_array_equal(t["id"], tables[0]["id"])
        out.append(np.stack([np.column_stack([t["a_hat"], t["a"], np.log(np.maximum(t[feature], 1e-6))])
                             for t in tables]))
    return out


# -------------------------------------------------------------------------------------- procedures
def error(d):
    return np.abs(d[:, AHAT] - d[:, AGE])


def knots(x):
    q = np.quantile(x, (0.05, 0.35, 0.65, 0.95))
    return q if (np.diff(q) > 1e-9).all() else np.linspace(x.min(), x.max() + 1e-6, 4)


def quantile_fit(X, y, tau):
    """Linear quantile regression through its dual linear programme."""
    r = linprog(-y, A_eq=X.T, b_eq=np.zeros(X.shape[1]), bounds=(tau - 1, tau), method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return -r.eqlin.marginals


def design(train, kind):
    """Basis fitted on train: splines of predicted age, optionally with splines of residual ln u."""
    ka = knots(train[:, AHAT])
    lo, hi = np.quantile(train[:, AHAT], (0.005, 0.995))
    mean, sd = train[:, AHAT].mean(), train[:, AHAT].std()
    trend = np.linalg.lstsq(spline_basis(train[:, AHAT], ka), train[:, LNU], rcond=None)[0]
    rsd = (train[:, LNU] - spline_basis(train[:, AHAT], ka) @ trend).std() + 1e-9

    def z(d):
        return np.clip((d[:, LNU] - spline_basis(d[:, AHAT], ka) @ trend) / rsd, -3, 3)

    kz = knots(z(train))

    def basis(d):
        x = np.clip(d[:, AHAT], lo, hi)
        B = spline_basis(x, ka)
        if kind == "age":
            return B
        Z = spline_basis(z(d), kz)[:, 1:]
        if kind == "additive":
            return np.column_stack([B, Z])
        a = ((x - mean) / sd)[:, None]
        return np.column_stack([B, Z, Z[:, :1] * a, Z[:, :1] * a**2])

    return basis


def as_table(d):
    return {"a_hat": d[:, AHAT], "a": d[:, AGE], "u": np.exp(d[:, LNU])}


def quadratic_scale(train, use_u):
    sc = A.fit_scales(as_table(train), "u")
    return lambda d: sc("age+u" if use_u else "age_only", as_table(d))


def spline_scale(train, use_u):
    B = design(train, "age")
    coef = np.linalg.lstsq(B(train), np.column_stack([error(train), train[:, LNU]]), rcond=None)[0]

    def g(d):
        return np.maximum(B(d) @ coef[:, 0], 0.5)

    if not use_u:
        return g
    res = train[:, LNU] - B(train) @ coef[:, 1]
    mu, sd = res.mean(), res.std() + 1e-9
    z = (res - mu) / sd
    y = np.log(np.maximum(error(train), 0.1) / g(train))
    beta = z @ (y - y.mean()) / max(z @ z, 1e-12)
    return lambda d: g(d) * np.exp(np.clip(beta * (d[:, LNU] - B(d) @ coef[:, 1] - mu) / sd, -1.5, 1.5))


def quantile_scale(kind):
    def fit(train, use_u):
        B = design(train, kind if use_u else "age")
        X = B(train)
        b = quantile_fit(X, np.log(np.maximum(error(train), 0.1)), 1 - ALPHA)
        lo, hi = (X @ b).min(), (X @ b).max()
        return lambda d: np.exp(np.clip(B(d) @ b, lo, hi))
    return fit


def tree_scale(train, use_u):
    from sklearn.ensemble import HistGradientBoostingRegressor
    cols = [AHAT, LNU] if use_u else [AHAT]
    m = HistGradientBoostingRegressor(loss="quantile", quantile=1 - ALPHA, max_iter=80, learning_rate=0.06,
                                      max_leaf_nodes=6, min_samples_leaf=30, l2_regularization=1.0,
                                      early_stopping=False)
    m.fit(train[:, cols], np.log(np.maximum(error(train), 0.1)))
    return lambda d: np.exp(m.predict(d[:, cols]))


def trend_scale(train, _):
    """exp(h(a_hat)): the spline age trend of ln u, with all other information in u removed."""
    B = design(train, "age")
    b = np.linalg.lstsq(B(train), train[:, LNU], rcond=None)[0]
    return lambda d: np.exp(B(d) @ b)


def scaled(fit):
    def procedure(train, cal, test, use_u):
        b = fit(train, use_u)
        half = A.conformal_q(error(cal) / b(cal), ALPHA) * b(test)
        return test[:, AHAT] - half, test[:, AHAT] + half
    return procedure


def asymmetric_cqr(train, cal, test, use_u):
    B = design(train, "additive" if use_u else "age")
    X, r = B(train), train[:, AGE] - train[:, AHAT]
    bl, bh = quantile_fit(X, r, ALPHA / 2), quantile_fit(X, r, 1 - ALPHA / 2)

    def curve(d, b):
        return np.clip(B(d) @ b, (X @ b).min(), (X @ b).max())

    rc = cal[:, AGE] - cal[:, AHAT]
    q = A.conformal_q(np.maximum(curve(cal, bl) - rc, rc - curve(cal, bh)), ALPHA)
    lo, hi = curve(test, bl) - q, curve(test, bh) + q
    return test[:, AHAT] + lo, test[:, AHAT] + np.maximum(lo, hi)


def mondrian(train, cal, test, use_u):
    bins = 3 if use_u else 6
    edges = np.quantile(train[:, AHAT], np.linspace(0, 1, bins + 1)[1:-1])
    k = np.digitize(train[:, AHAT], edges)
    cut = np.array([np.median(train[k == i, LNU]) for i in range(bins)])

    def group(d):
        g = np.digitize(d[:, AHAT], edges)
        return 2 * g + (d[:, LNU] > cut[g]) if use_u else g

    g, e = group(cal), error(cal)
    q = np.array([A.conformal_q(e[g == i] if (g == i).sum() >= 10 else e, ALPHA) for i in range(6)])
    half = q[group(test)]
    return test[:, AHAT] - half, test[:, AHAT] + half


PROCEDURES = {"quadratic_slope": scaled(quadratic_scale), "spline_slope": scaled(spline_scale),
              "additive_qr": scaled(quantile_scale("additive")),
              "interaction_qr": scaled(quantile_scale("interaction")),
              "asymmetric_cqr": asymmetric_cqr, "mondrian": mondrian, "boosted_trees": scaled(tree_scale)}
SINGLE = {"fixed": scaled(lambda t, _: lambda d: np.ones(len(d))),
          "raw_u": scaled(lambda t, _: lambda d: np.maximum(np.exp(d[:, LNU]), 1e-3)),
          "u_trend": scaled(trend_scale)}


# ------------------------------------------------------------------------------------- evaluation
def outcome(lo, hi, d):
    a = d[:, AGE]
    miss = np.maximum(lo - a, 0) + np.maximum(a - hi, 0)
    return np.stack([hi - lo, miss == 0, hi - lo + 2 / ALPHA * miss])


def make_folds(n_cal, n_test, seed):
    rng = np.random.default_rng(seed)
    blocks = [np.array_split(rng.permutation(g), 5) for g in (np.arange(n_cal), n_cal + np.arange(n_test))]
    return [np.concatenate(b) for b in zip(*blocks)]


def evaluate(data, folds, names, draw=None):
    """{(procedure, use_u): [width, coverage, score] internal + external}, averaged over seeds."""
    tune, cal, test, ext = data
    pool = np.concatenate([cal, test], axis=1)
    it, ix = (np.arange(tune.shape[1]), np.arange(ext.shape[1])) if draw is None else (draw[0], draw[2])
    parts = folds if draw is None else draw[1]
    out = {}
    for name, use_u in [(k, u) for k in names if k in PROCEDURES for u in (0, 1)] + [(k, 0) for k in names if k in SINGLE]:
        f = PROCEDURES.get(name) or SINGLE[name]
        inner, outer = [], []
        for s in range(len(tune)):
            for j in range(5):
                a, b, c, d = (pool[s][parts[i]] for i in range(5) if i != j)
                fitted = np.concatenate([tune[s][it], a, b]), np.concatenate([c, d])
                for target, store in ((pool[s][parts[j]], inner), (ext[s][ix], outer)):
                    store.append(outcome(*f(*fitted, target, use_u), target))
        out[name, use_u] = np.concatenate([np.concatenate(v, axis=1).mean(1) for v in (inner, outer)])
    return out


def resample(data, folds, rng):
    nt, nx = data[0].shape[1], data[3].shape[1]
    return (rng.integers(nt, size=nt), [f[rng.integers(len(f), size=len(f))] for f in folds],
            rng.integers(nx, size=nx))


def change(res, x, y, i):
    return 100 * (res[x][i] / res[y][i] - 1)


def analyse(job):
    task, head, n_boot, tree_boot = job
    data = cases(task, head)
    folds = make_folds(data[1].shape[1], data[2].shape[1], 8801)
    names = list(PROCEDURES) + list(SINGLE)
    point = evaluate(data, folds, names)
    other = [evaluate(data, make_folds(data[1].shape[1], data[2].shape[1], s), [n for n in names if n != "boosted_trees"])
             for s in range(8802, 8806)]
    rng = np.random.default_rng(A.BOOT_SEED)
    draws = []
    for b in range(n_boot):
        use = names if b < tree_boot else [n for n in names if n != "boosted_trees"]
        draws.append(evaluate(data, folds, use, resample(data, folds, rng)))
    label = DENTAL[head] if task == "Dental" else BRAIN[head][0]
    pairs = [(n, (n, 1), (n, 0)) for n in PROCEDURES] + [("raw_u_vs_fixed", ("raw_u", 0), ("fixed", 0)),
             ("raw_u_vs_quadratic_age", ("raw_u", 0), ("quadratic_slope", 0)),
             ("raw_u_vs_u_trend", ("raw_u", 0), ("u_trend", 0))]
    rows = []
    for name, x, y in pairs:
        for k, pop in enumerate(("internal", "external")):
            row = dict(task=task, head=label, population=pop, comparison=name)
            row.update(width_ref=point[y][3 * k], width=point[x][3 * k], coverage_ref=point[y][3 * k + 1],
                       coverage=point[x][3 * k + 1], score_ref=point[y][3 * k + 2], score=point[x][3 * k + 2])
            for metric, i in (("width", 3 * k), ("score", 3 * k + 2)):
                v = [change(d, x, y, i) for d in draws if x in d]
                row[f"d{metric}_pct"] = change(point, x, y, i)
                row[f"d{metric}_lo"], row[f"d{metric}_hi"] = np.percentile(v, [2.5, 97.5]) if v else (np.nan,) * 2
                alt = [change(d, x, y, i) for d in other if x in d]
                row[f"d{metric}_partitions"] = f"{min(alt):.2f};{max(alt):.2f}" if alt else ""
            row["boot"] = sum(x in d for d in draws)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------- matched
MATCHED = {"quadratic_slope": quadratic_scale, "spline_slope": spline_scale, "additive_qr": quantile_scale("additive")}


def evaluate_matched(data, folds, draw=None):
    tune, cal, test, ext = data
    pool = np.concatenate([cal, test], axis=1)
    it, ix = (np.arange(tune.shape[1]), np.arange(ext.shape[1])) if draw is None else (draw[0], draw[2])
    parts = folds if draw is None else draw[1]
    out = {}
    for name, fit in MATCHED.items():
        for use_u in (0, 1):
            store = []
            for s in range(len(tune)):
                for j in range(5):
                    a, b = (pool[s][parts[i]] for i in [i for i in range(5) if i != j][:2])
                    d = ext[s][ix]
                    scale = fit(np.concatenate([tune[s][it], a, b]), use_u)(d)
                    half = A.conformal_q(error(d) / scale, ALPHA) * scale
                    store.append(outcome(d[:, AHAT] - half, d[:, AHAT] + half, d).mean(1))
            out[name, use_u] = np.mean(store, axis=0)
    return out


def analyse_matched(job):
    task, head, n_boot = job
    data = cases(task, head)
    folds = make_folds(data[1].shape[1], data[2].shape[1], 8801)
    point = evaluate_matched(data, folds)
    rng = np.random.default_rng(A.BOOT_SEED)
    draws = [evaluate_matched(data, folds, resample(data, folds, rng)) for _ in range(n_boot)]
    rows = []
    for name in MATCHED:
        row = dict(task=task, head=DENTAL[head] if task == "Dental" else BRAIN[head][0], procedure=name, boot=n_boot,
                   width_ref=point[name, 0][0], coverage_ref=point[name, 0][1], coverage=point[name, 1][1])
        for metric, i in (("width", 0), ("score", 2)):
            v = [change(d, (name, 1), (name, 0), i) for d in draws]
            row[f"d{metric}_pct"] = change(point, (name, 1), (name, 0), i)
            row[f"d{metric}_lo"], row[f"d{metric}_hi"] = np.percentile(v, [2.5, 97.5])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------- control
SIGNALS = {"none": lambda p, v: np.ones_like(v), "monotone": lambda p, v: np.exp(0.5 * v),
           "u_shaped": lambda p, v: np.exp(0.6 * (np.abs(v) - 0.8)),
           "older_only": lambda p, v: np.exp(np.where(p > 40, 0.7 * v, 0)),
           "threshold": lambda p, v: np.where(v > 1, 3.0, 1.0)}


def control(job):
    """One simulated study at the dental refit sizes. v is the part of ln u beyond predicted age."""
    kind, seed = job
    rng = np.random.default_rng([9101, seed])
    n = 259 + 260 + 521
    p, v = rng.uniform(8, 70, n), rng.standard_normal(n)
    a = p + (1 + 0.05 * np.abs(p - 15)) * SIGNALS[kind](p, v) * rng.laplace(size=n)
    d = np.stack([p, a, 0.02 * p + 0.3 * v], axis=1)[None]
    res = evaluate([d[:, :259], d[:, 259:519], d[:, 519:], d[:, :50]], make_folds(260, 521, seed), list(PROCEDURES))
    return [(change(res, (k, 1), (k, 0), 0), change(res, (k, 1), (k, 0), 2)) for k in PROCEDURES]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--tree-boot", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--studies", type=int, default=100)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.control:
            rows = []
            for kind in SIGNALS:
                v = np.array(list(pool.map(control, [(kind, s) for s in range(args.studies)])))
                for i, name in enumerate(PROCEDURES):
                    rows.append(dict(signal=kind, procedure=name, studies=args.studies,
                                     dwidth_mean=v[:, i, 0].mean(), dwidth_sd=v[:, i, 0].std(),
                                     dscore_mean=v[:, i, 1].mean(), dscore_sd=v[:, i, 1].std()))
                print(kind, "done", flush=True)
            write(OUT / "flexible_control.csv", rows)
            return
        if args.matched:
            rows = []
            for part in pool.map(analyse_matched, [("MRI", h, args.boot) for h in BRAIN] + [("Dental", h, args.boot) for h in DENTAL]):
                rows += part
                write(OUT / "flexible_matched.csv", rows)
                print(part[0]["head"], "done", flush=True)
            return
        jobs = [("Dental", h, args.boot, args.tree_boot) for h in DENTAL] + [("MRI", h, args.boot, args.tree_boot) for h in BRAIN]
        rows = []
        for job, part in zip(jobs, pool.map(analyse, jobs)):
            rows += part
            write(OUT / "flexible_audit.csv", rows)
            print(*job[:2], "done", flush=True)


if __name__ == "__main__":
    main()
