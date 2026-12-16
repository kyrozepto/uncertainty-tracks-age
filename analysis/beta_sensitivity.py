"""Post-hoc 90% interval sensitivity to the objective and age dependence of beta."""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from sensitivity import A, HERE, load_cases


TAU = 0.90
INTERACTION_PENALTY = 0.02
VARIANTS = ("age_only", "ols", "quantile", "quantile_age_interaction")
REFERENCES = (0, 0, 1, 2)


def quantile_slopes(target, z, age_z=None):
    """Fit an intercept and slopes with pinball loss and optional L1 shrinkage."""
    # The dual has one bounded variable per row and two equality constraints.
    # The negatives of the constraint marginals recover the primal coefficients.
    equality = np.stack((np.ones_like(z), z))
    inequality = None if age_z is None else np.stack((age_z, -age_z))
    limit = None if age_z is None else np.full(2, len(z) * INTERACTION_PENALTY)
    result = linprog(
        -target, A_eq=equality, b_eq=np.zeros(2), A_ub=inequality, b_ub=limit,
        bounds=(TAU - 1, TAU), method="highs-ds", options={"presolve": False},
    )
    if not result.success:
        raise RuntimeError(f"Quantile regression failed: {result.message}")
    beta = -result.eqlin.marginals[1]
    interaction = np.diff(result.ineqlin.marginals)[0] if age_z is not None else 0.0
    return beta, interaction


def fit(tune, feature):
    sc = A.fit_scales(tune, feature)
    age = tune["a_hat"]
    center, spread = age.mean(), age.std()
    z = sc.z(np.maximum(tune[feature], 1e-6), age)
    target = np.log(np.maximum(np.abs(age - tune["a"]), 0.1) / sc.g(age))
    beta, _ = quantile_slopes(target, z)
    beta_age, interaction = quantile_slopes(target, z, (age - center) / spread * z)
    return sc, center, spread, beta, beta_age, interaction


def scales(table, fitted, feature, indices):
    sc, center, spread, beta, beta_age, interaction = fitted
    age = table["a_hat"][indices]
    g = sc.g(age)
    z = sc.z(np.maximum(table[feature][indices], 1e-6), age)
    age_beta = beta_age + interaction * (age - center) / spread
    exponent = np.stack((np.zeros_like(z), sc.beta * z, beta * z, age_beta * z))
    return g * np.exp(np.clip(exponent, -1.5, 1.5))


def evaluate(cal_test, fits, feature, cal_indices, test_indices, groups):
    """Return group-by-scale mean widths and coverage, plus overall oracle widths."""
    cal_rank = math.ceil((len(cal_indices) + 1) * TAU) - 1
    oracle_rank = math.ceil(len(test_indices) * TAU) - 1
    widths = np.zeros((len(VARIANTS), len(test_indices)))
    covered = np.zeros_like(widths)
    oracle = np.zeros(len(VARIANTS))
    for (cal, test), fitted in zip(cal_test, fits):
        cal_scale = scales(cal, fitted, feature, cal_indices)
        test_scale = scales(test, fitted, feature, test_indices)
        cal_scores = cal["error"][cal_indices] / cal_scale
        test_error = test["error"][test_indices]
        q = np.partition(cal_scores, cal_rank, axis=1)[:, cal_rank]
        width = 2 * q[:, None] * test_scale
        widths += width
        covered += (test_error <= width / 2)
        oracle_q = np.partition(test_error / test_scale, oracle_rank, axis=1)[:, oracle_rank]
        oracle += 2 * oracle_q * test_scale.mean(axis=1)

    counts = groups.sum(axis=1, keepdims=True) * len(fits)
    return (
        (groups @ widths.T) / counts,
        (groups @ covered.T) / counts,
        oracle / len(fits),
    )


def prepare(seeds):
    """Keep shared case order and reuse source calibration across populations."""
    keys = list(seeds[0][1])
    tune = [tab for tab, _ in seeds]
    cal_test = {name: [pops[name] for _, pops in seeds] for name in keys}
    for tables in [tune] + [list(role) for pops in cal_test.values() for role in zip(*pops)]:
        for table in tables[1:]:
            np.testing.assert_array_equal(table["id"], tables[0]["id"])
            np.testing.assert_array_equal(table["a"], tables[0]["a"])

    def with_error(table):
        return dict(table, error=np.abs(table["a_hat"] - table["a"]))

    cal_test = {
        name: [(with_error(cal), with_error(test)) for cal, test in roles]
        for name, roles in cal_test.items()
    }
    groups = {}
    for name, roles in cal_test.items():
        ages = roles[0][1]["a"]
        masks = {tag: (ages >= lo) & (ages < hi) for lo, hi, tag in A.AGE_BANDS}
        groups[name] = {"overall": np.ones(len(ages), dtype=bool)}
        groups[name].update({tag: mask for tag, mask in masks.items() if mask.sum() >= A.MIN_BAND_N})
    return tune, cal_test, groups


def contrasts(summary):
    width, coverage, oracle = summary
    delta = 100 * (width / width[..., :1] - 1)
    oracle_delta = 100 * (oracle / oracle[..., :1] - 1)
    return delta, 100 * coverage, oracle_delta


def bounds(values, level):
    tail = 50 * (1 - level)
    return np.nanpercentile(values, (tail, 100 - tail), axis=0)


def analyze(case, n_boot):
    task, head, feature, level, seeds = case
    tune, cal_test, groups = prepare(seeds)
    masks = {name: np.stack(list(bands.values())) for name, bands in groups.items()}
    n_tune = len(tune[0]["a"])
    sizes = {name: tuple(len(tab["a"]) for tab in roles[0]) for name, roles in cal_test.items()}
    point_fits = [fit(tab, feature) for tab in tune]
    points = {
        name: evaluate(roles, point_fits, feature, np.arange(sizes[name][0]),
                       np.arange(sizes[name][1]), masks[name])
        for name, roles in cal_test.items()
    }
    rng = np.random.default_rng(A.BOOT_SEED)
    draws = {name: [] for name in cal_test}
    interaction_draws = []
    for _ in range(n_boot):
        it = rng.integers(n_tune, size=n_tune)
        fits = [fit(A.subset(tab, it), feature) for tab in tune]
        interaction_draws.append(np.mean([fitted[-1] for fitted in fits]))
        source_ic = rng.integers(sizes["internal"][0], size=sizes["internal"][0])
        for name, roles in cal_test.items():
            n_cal, n_test = sizes[name]
            ic = rng.integers(n_cal, size=n_cal) if name == "external_E1" else source_ic
            ie = rng.integers(n_test, size=n_test)
            with np.errstate(invalid="ignore"):
                # A resample can omit a band, in which case its metrics are missing.
                draws[name].append(evaluate(roles, fits, feature, ic, ie, masks[name][:, ie]))

    comparison_rows, band_rows = [], []
    interaction_lo, interaction_hi = bounds(interaction_draws, level)
    for name, (width, coverage, _) in points.items():
        delta, coverage_pct, oracle_delta = contrasts(points[name])
        boot = tuple(np.stack(metric) for metric in zip(*draws[name]))
        bd, bc, bo = contrasts(boot)
        for group, (band, mask) in enumerate(groups[name].items()):
            ci_level = level if band == "overall" else 0.95
            for v, (variant, ref) in enumerate(zip(VARIANTS, REFERENCES)):
                delta_lo, delta_hi = bounds(bd[:, group, v], ci_level)
                shift_lo, shift_hi = bounds(bd[:, group, v] - bd[:, group, ref], ci_level)
                cov_lo, cov_hi = bounds(bc[:, group, v] - bc[:, group, ref], ci_level)
                row = dict(
                    task=task, head=head, feature=feature, population=name, nominal=TAU,
                    variant=variant, reference=VARIANTS[ref], n=int(mask.sum()), ci_level=ci_level,
                    mean_width_y=width[group, v], coverage=coverage[group, v],
                    delta_w_pct=delta[group, v], delta_ci_low=delta_lo, delta_ci_high=delta_hi,
                    width_shift_pp=delta[group, v] - delta[group, ref],
                    width_shift_ci_low=shift_lo, width_shift_ci_high=shift_hi,
                    coverage_shift_pp=coverage_pct[group, v] - coverage_pct[group, ref],
                    coverage_shift_ci_low=cov_lo, coverage_shift_ci_high=cov_hi,
                )
                if band == "overall":
                    oracle_lo, oracle_hi = bounds(bo[:, v] - bo[:, ref], ci_level)
                    comparison_rows.append(dict(
                        **row, oracle_delta_pct=oracle_delta[v],
                        oracle_shift_pp=oracle_delta[v] - oracle_delta[ref],
                        oracle_shift_ci_low=oracle_lo, oracle_shift_ci_high=oracle_hi,
                        interaction_mean=np.mean([fitted[-1] for fitted in point_fits]) if v == 3 else "",
                        interaction_ci_low=interaction_lo if v == 3 else "",
                        interaction_ci_high=interaction_hi if v == 3 else "",
                    ))
                else:
                    band_rows.append(dict(**row, band=band))
    return comparison_rows, band_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boot", type=int, default=A.BOOT_N)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=HERE.parent / "result" / "sensitivity")
    args = parser.parse_args()
    if min(args.boot, args.jobs) < 1:
        parser.error("--boot and --jobs must be positive")
    cases = load_cases()
    analyze_case = partial(analyze, n_boot=args.boot)
    if args.jobs == 1:
        results = [analyze_case(case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases))) as pool:
            pending = {pool.submit(analyze_case, case): i for i, case in enumerate(cases)}
            results = [None] * len(cases)
            for future in as_completed(pending):
                i = pending[future]
                results[i] = future.result()
                print(*cases[i][:3], "complete", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(("beta_comparison", "beta_bands")):
        rows = [row for result in results for row in result[index]]
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
