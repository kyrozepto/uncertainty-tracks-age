"""Post-hoc sensitivity of the age-matched audit to the form of g and h.

Run with Python, NumPy and SciPy. It reuses the registered prediction loaders
and role assignments, and writes aggregate results beside this script.
"""

from __future__ import annotations

import argparse
import csv
import math
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WS = HERE.parent
CODE = WS


def load_module(name, path):
    spec = spec_from_file_location(name, CODE / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dental = load_module("registered_dental", "notebooks19/02_dental_seeds_analysis.py")
brain = load_module("registered_brain", "notebooks18/03_d2_analysis.py")
# The frozen dental runner looks for seed-42 outputs one level above its repository.
# Point it at result/ inside this repository without editing the frozen file.
dental.SEED42 = WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds"
A = dental.A

KNOT_QUANTILES = (0.05, 0.35, 0.65, 0.95)
# Names and the basis index for g and h, respectively (0 = quadratic, 1 = spline).
VARIANTS = (("quadratic", 0, 0), ("spline_g", 1, 0), ("spline_h", 0, 1), ("spline_both", 1, 1))


def spline_basis(x, knots):
    """Restricted cubic regression basis, including intercept and linear term."""
    x = (x - knots[0]) / (knots[-1] - knots[0])
    k = (knots - knots[0]) / (knots[-1] - knots[0])
    cubic = np.maximum(x[:, None] - k, 0.0) ** 3
    weights = (k[-1] - k[:-2]) / (k[-1] - k[-2])
    nonlinear = cubic[:, :-2] - cubic[:, -2, None] * weights + cubic[:, -1, None] * (weights - 1)
    return np.column_stack((np.ones_like(x), x, nonlinear))


def fitted_scales(tune, cal, test, indices):
    """Fit on sampled tune rows and return (variant, scale, row) arrays."""
    it, ic, ie = indices
    tune, cal, test = tune[it], cal[ic], test[ie]
    x, error, log_u = np.concatenate((tune, cal, test)).T
    n_tune, n_cal = len(tune), len(cal)
    knots = np.quantile(x[:n_tune], KNOT_QUANTILES)
    if np.any(np.diff(knots) <= 0):
        raise ValueError(f"Predicted-age knots must be distinct: {knots}")
    x_quad = (x - knots[0]) / (knots[-1] - knots[0])
    quadratic = np.column_stack((np.ones_like(x), x_quad, x_quad ** 2))
    response = np.column_stack((error, log_u))[:n_tune]
    fits = np.stack([
        (basis @ np.linalg.lstsq(basis[:n_tune], response, rcond=None)[0]).T
        for basis in (quadratic, spline_basis(x, knots))
    ])
    g = np.maximum(fits[:, 0], 0.5)
    residual = log_u - fits[:, 1]
    z = (residual - residual[:, :n_tune].mean(axis=1, keepdims=True)) / (
        residual[:, :n_tune].std(axis=1, keepdims=True) + 1e-9
    )
    target = np.log(np.maximum(error[:n_tune], 0.1) / g[:, :n_tune])
    target -= target.mean(axis=1, keepdims=True)
    centered_z = z[:, :n_tune] - z[:, :n_tune].mean(axis=1, keepdims=True)
    beta = (target @ centered_z.T) / np.maximum(np.sum(centered_z ** 2, axis=1), 1e-12)
    scales = np.array([
        (g[i], g[i] * np.exp(np.clip(beta[i, j] * z[j], -1.5, 1.5)))
        for _, i, j in VARIANTS
    ])
    cal_end = n_tune + n_cal
    return scales[..., n_tune:cal_end], scales[..., cal_end:]


def half_widths(seed_roles, indices, details=False):
    _, ic, ie = indices
    cal_ranks = [math.ceil((len(ic) + 1) * (1 - alpha)) - 1 for alpha in A.ALPHAS]
    oracle_ranks = [math.ceil(len(ie) * (1 - alpha)) - 1 for alpha in A.ALPHAS]
    half_width, oracle_width, covered = [], [], []
    for tune, cal, test in seed_roles:
        cal_scale, test_scale = fitted_scales(tune, cal, test, indices)
        cal_scores = np.partition(cal[ic, 1] / cal_scale, cal_ranks, axis=-1)
        q = cal_scores[..., cal_ranks]
        mean_scale = test_scale.mean(axis=-1, keepdims=True)
        if details:
            half = q[..., None, :] * test_scale[..., None]
            test_scores = np.partition(test[ie, 1] / test_scale, oracle_ranks, axis=-1)
            half_width.append(half)
            oracle_width.append(test_scores[..., oracle_ranks] * mean_scale)
            covered.append(test[ie, 1, None] <= half)
        else:
            half_width.append(q * mean_scale)
    if not details:
        return np.mean(half_width, axis=0)
    return tuple(np.mean(values, axis=0) for values in (half_width, oracle_width, covered))


def bootstrap(seed_roles, sizes, n_boot, level):
    rng = np.random.default_rng(A.BOOT_SEED)
    draws = []
    for _ in range(n_boot):
        indices = tuple(rng.integers(0, n, n) for n in sizes)
        widths = half_widths(seed_roles, indices)
        draws.append(100 * (widths[:, 1] / widths[:, 0] - 1))
    draws = np.asarray(draws)
    limits = [50 * (1 - level), 100 - 50 * (1 - level)]
    return np.percentile(draws, limits, axis=0), np.percentile(draws - draws[:, :1], limits, axis=0)


def summaries(triples, feature, context, n_boot, level):
    for role in zip(*triples):
        for tab in role[1:]:
            np.testing.assert_array_equal(role[0]["id"], tab["id"])
            np.testing.assert_array_equal(role[0]["a"], tab["a"])
    seed_roles = [
        [np.column_stack((t["a_hat"], np.abs(t["a_hat"] - t["a"]), np.log(np.maximum(t[feature], 1e-6))))
         for t in roles]
        for roles in triples
    ]
    sizes = [len(role) for role in seed_roles[0]]
    indices = tuple(np.arange(n) for n in sizes)
    half, oracle, covered = half_widths(seed_roles, indices, details=True)
    ci, shift_ci = bootstrap(seed_roles, sizes, n_boot, level)
    width = 2 * half.mean(axis=-2)
    coverage = covered.mean(axis=-2)
    delta = 100 * (width[:, 1] / width[:, 0] - 1)
    age_band = A.band_of(triples[0][2]["a"])
    comparison, bands = [], []
    for v, (variant, _, _) in enumerate(VARIANTS):
        for a, alpha in enumerate(A.ALPHAS):
            lo, hi = ci[:, v, a]
            shift_lo, shift_hi = shift_ci[:, v, a]
            comparison.append(dict(
                **context, variant=variant, nominal=1-alpha, n=sizes[-1], ci_level=level,
                width_age_only=width[v, 0, a], width_age_u=width[v, 1, a],
                coverage_age_only=coverage[v, 0, a], coverage_age_u=coverage[v, 1, a],
                delta_w_pct=delta[v, a], ci_low=lo, ci_high=hi,
                shift_from_quadratic_pp=delta[v, a] - delta[0, a],
                shift_ci_low=shift_lo, shift_ci_high=shift_hi,
                oracle_delta_pct=100 * (oracle[v, 1, a] / oracle[v, 0, a] - 1),
            ))
            for _, _, tag in A.AGE_BANDS:
                keep = age_band == tag
                if keep.sum() >= A.MIN_BAND_N:
                    bands.append(dict(
                        **context, variant=variant, nominal=1-alpha, band=tag, n=int(keep.sum()),
                        coverage_age_only=covered[v, 0, keep, a].mean(),
                        coverage_age_u=covered[v, 1, keep, a].mean(),
                        width_age_only=2 * half[v, 0, keep, a].mean(),
                        width_age_u=2 * half[v, 1, keep, a].mean(),
                    ))
    return comparison, bands


def load_cases():
    dental.check_registration()
    brain.check_registration()
    s1 = WS / "result" / "nb19" / "s1" / "s1" / "preds"
    brain_runs = brain.load(CODE / "result" / "nb18" / "d2_core")
    dental_cases = [
        ("Dental", dental.LABEL[head], feature, 1 - 0.05 / dental.N_HEADS,
         [dental.populations(dental.load(head, seed, s1)) for seed in dental.SEEDS])
        for head in dental.MODELS
        for feature in (dental.PRIMARY,) + dental.SECONDARY.get(head, ())
    ]
    brain_cases = [
        ("OpenBHB", label, A.PRIMARY_FEATURE[head], 1 - 0.05 / A.N_TESTED_HEADS,
         [(brain_runs[head, seed]["tune"], brain.populations(brain_runs[head, seed])) for seed in brain.SEEDS])
        for head, label in (("dldl", "DLDL fixed"), ("adaptive", "DLDL adaptive"), ("laplace", "Laplace"))
    ]
    return dental_cases + brain_cases


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boot", type=int, default=A.BOOT_N)
    parser.add_argument("--out", type=Path, default=WS / "result" / "sensitivity")
    args = parser.parse_args()
    if args.boot < 1:
        parser.error("--boot must be positive")

    comparison, bands = [], []
    for task, head, feature, level, seeds in load_cases():
        for population in seeds[0][1]:
            print(task, head, feature, population, flush=True)
            triples = [(tune, *pops[population]) for tune, pops in seeds]
            context = dict(task=task, head=head, feature=feature, population=population)
            rows, band_rows = summaries(triples, feature, context, args.boot, level)
            comparison.extend(rows)
            bands.extend(band_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("comparison", comparison), ("bands", bands)):
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run()
