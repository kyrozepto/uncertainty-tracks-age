"""Post-hoc CPU comparisons using the saved F0049 predictions.

At nominal 90%, audit between-seed disagreement and pooled member spread
for each dental head. For adaptive DLDL, compare two conformalized quantile
regressions (CQR) fitted to signed residuals from the same ensemble mean.
The age-only CQR uses a quadratic in predicted age. The second adds
age-residualized log member spread and log disagreement. Both fit the 5th
and 95th percentiles on tune cases and calibrate on the existing splits.
The bootstrap holds the trained age predictors fixed and refits the
interval pipeline. Internal ensemble CIs adjust over four disagreement
comparisons. The remaining intervals are pointwise and exploratory.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from sensitivity import A, HERE, WS, dental


ALPHA = 0.10
ADAPTIVE = "M3_dldl_adaptive"
AGE_ONLY = "age_only"
AGE_CQR = "age_only_cqr"
OUTPUT_CQR = "age_plus_outputs_cqr"
FEATURES = ("member_sd", "disagreement")
PREDICTIONS = WS / "result" / "nb19" / "s1" / "s1" / "preds"
OUTPUT = HERE / "dental_baselines"


def ensemble(model):
    runs = [dental.load(model, seed, PREDICTIONS) for seed in dental.SEEDS]
    tables = {}
    for role in runs[0]:
        first, *other = (run[role] for run in runs)
        if len(np.unique(first["id"])) != len(first["id"]):
            raise ValueError(f"Duplicate case IDs in {model} {role}")
        for table in other:
            np.testing.assert_array_equal(table["id"], first["id"])
            np.testing.assert_array_equal(table["a"], first["a"])
        ages = np.stack([run[role]["a_hat"] for run in runs])
        spreads = np.stack([run[role]["s"] for run in runs])
        if not np.isfinite(ages).all() or not np.isfinite(spreads).all():
            raise ValueError(f"Non-finite predictions in {model} {role}")
        tables[role] = {
            "id": first["id"], "a": first["a"], "a_hat": ages.mean(axis=0),
            "member_sd": np.sqrt(np.mean(spreads ** 2, axis=0)),
            "disagreement": np.maximum(ages.std(axis=0, ddof=1), 1e-6),
        }
    return dental.populations(tables)


def percent_change(width, baseline):
    return 100 * (width / baseline - 1)


def bands(model, population, method, test, width, covered):
    labels = A.band_of(test["a"])
    for _, _, band in A.AGE_BANDS:
        keep = labels == band
        if keep.sum() >= A.MIN_BAND_N:
            yield {
                "model": model, "population": population, "method": method, "band": band,
                "n": int(keep.sum()), "coverage": covered[keep].mean(),
                "mean_width": width[keep].mean(),
            }


def comparison(model, population, method, reference, test, intervals, ci, level, oracle):
    width, cover = intervals[method]
    base_width, base_cover = intervals[reference]
    return {
        "model": model, "population": population, "method": method, "reference": reference,
        "n": len(width), "ensemble_mae": np.mean(np.abs(test["a"] - test["a_hat"])),
        "reference_width": base_width.mean(), "mean_width": width.mean(),
        "delta_w_pct": percent_change(width.mean(), base_width.mean()),
        "ci_low": ci[0], "ci_high": ci[1], "ci_level": level,
        "reference_coverage": base_cover.mean(), "coverage": cover.mean(),
        "oracle_delta_pct": oracle,
    }


def audit_ensemble(model, tune, populations):
    findings, age_bands = [], []
    for population, (cal, test) in populations.items():
        for feature in FEATURES:
            triple = [(tune, cal, test)]
            method = f"age_plus_{feature}"
            scales = A.fit_scales(tune, feature)
            result = A.intervals(scales, cal, test, ALPHA)
            intervals = {
                AGE_ONLY: (2 * result["age_only"]["half"], result["age_only"]["cover"]),
                method: (2 * result["age+u"]["half"], result["age+u"]["cover"]),
            }
            level = 1 - 0.05 / len(dental.MODELS) if population == "internal" and feature == "disagreement" else 0.95
            ci = A.pipeline_bootstrap_ci(triple, feature, ALPHA, "age+u", level)
            oracle, oracle_lo, oracle_hi = A.oracle_delta(triple, feature, ALPHA)
            row = comparison(model, population, method, AGE_ONLY, test, intervals, ci, level, oracle)
            findings.append(dict(row, oracle_ci_low=oracle_lo, oracle_ci_high=oracle_hi,
                                 beta=scales.beta, **A.mechanism(test, feature)))
            age_bands.extend(bands(model, population, method, test, *intervals[method]))
        age_bands.extend(bands(model, population, AGE_ONLY, test, *intervals[AGE_ONLY]))
    return findings, age_bands


def quantile_coefficients(design, target, quantile):
    # Equality-constraint marginals from the dual recover the primal slopes.
    result = linprog(
        -target, A_eq=design.T, b_eq=np.zeros(design.shape[1]),
        bounds=(quantile - 1, quantile), method="highs-ds", options={"presolve": False},
    )
    if not result.success:
        raise RuntimeError(f"CQR quantile fit failed: {result.message}")
    return -result.eqlin.marginals


def fit_cqr(tune):
    age = tune["a_hat"]
    center, scale = age.mean(), age.std()
    z_age = (age - center) / scale
    base = np.column_stack((np.ones_like(z_age), z_age, z_age ** 2))
    log_outputs = np.column_stack([np.log(np.maximum(tune[f], 1e-6)) for f in FEATURES])
    age_fit = np.linalg.lstsq(base, log_outputs, rcond=None)[0]
    output_scale = np.maximum((log_outputs - base @ age_fit).std(axis=0), 1e-9)
    response = tune["a"] - age
    full = np.column_stack((base, (log_outputs - base @ age_fit) / output_scale))
    coeffs = tuple(
        np.column_stack([quantile_coefficients(design, response, tau)
                         for tau in (ALPHA / 2, 1 - ALPHA / 2)])
        for design in (base, full)
    )
    return center, scale, age_fit, output_scale, coeffs


def cqr_scores_and_bounds(fit, table):
    center, scale, age_fit, output_scale, coeffs = fit
    age = table["a_hat"]
    z_age = (age - center) / scale
    base = np.column_stack((np.ones_like(age), z_age, z_age ** 2))
    log_outputs = np.column_stack([np.log(np.maximum(table[f], 1e-6)) for f in FEATURES])
    full = np.column_stack((base, (log_outputs - base @ age_fit) / output_scale))
    # Sort the fitted endpoints before computing scores if the quantile curves cross.
    bounds = np.stack([np.sort(design @ coef, axis=1) for design, coef in zip((base, full), coeffs)])
    error = table["a"] - age
    scores = np.maximum(bounds[..., 0] - error, error - bounds[..., 1])
    return scores, bounds


def evaluate_cqr(cqr_fit, age_scale, cal, test, oracle=False):
    # For the descriptive equal-coverage comparison, resolve q on the test set.
    scores, bounds = cqr_scores_and_bounds(cqr_fit, test)
    cal_scores = scores if oracle else cqr_scores_and_bounds(cqr_fit, cal)[0]
    q = np.array([score_quantile(row, oracle) for row in cal_scores])[:, None]
    width = np.maximum(bounds[..., 1] - bounds[..., 0] + 2 * q, 0.0)
    table = test if oracle else cal
    ratio = np.abs(table["a"] - table["a_hat"]) / age_scale.g(table["a_hat"])
    half_age = score_quantile(ratio, oracle) * age_scale.g(test["a_hat"])
    return {
        AGE_ONLY: (2 * half_age, np.abs(test["a"] - test["a_hat"]) <= half_age),
        AGE_CQR: (width[0], scores[0] <= q[0]),
        OUTPUT_CQR: (width[1], scores[1] <= q[1]),
    }


def score_quantile(scores, oracle):
    if oracle:
        rank = int(np.ceil(len(scores) * (1 - ALPHA))) - 1
        return np.partition(scores, rank)[rank]
    return A.conformal_q(scores, ALPHA)


def cqr_bootstrap(tune, populations, contrasts):
    """Refit once per draw and share the source calibration draw across test populations."""
    rng = np.random.default_rng(A.BOOT_SEED)
    draws = {pop: np.empty((A.BOOT_N, len(contrasts))) for pop in populations}
    cal_size = len(populations["internal"][0]["a"])
    tune_size = len(tune["a"])
    for b in range(A.BOOT_N):
        sampled_tune = A.subset(tune, rng.integers(tune_size, size=tune_size))
        source_rows = rng.integers(cal_size, size=cal_size)
        cqr_fit = fit_cqr(sampled_tune)
        age_scale = A.fit_scales(sampled_tune, None)
        for pop, (cal, test) in populations.items():
            nc, ne = len(cal["a"]), len(test["a"])
            cal_rows = rng.integers(nc, size=nc) if pop == "external_E1" else source_rows
            eval_rows = rng.integers(ne, size=ne)
            intervals = evaluate_cqr(cqr_fit, age_scale, A.subset(cal, cal_rows), A.subset(test, eval_rows))
            means = {name: widths.mean() for name, (widths, _) in intervals.items()}
            draws[pop][b] = [percent_change(means[method], means[base]) for method, base in contrasts]
        if (b + 1) % 1000 == 0:
            print(f"CQR bootstrap {b + 1}/{A.BOOT_N}", flush=True)
    return {pop: np.percentile(values, [2.5, 97.5], axis=0).T for pop, values in draws.items()}


def audit_cqr(tune, populations):
    contrasts = ((OUTPUT_CQR, AGE_CQR), (OUTPUT_CQR, AGE_ONLY), (AGE_CQR, AGE_ONLY))
    cis = cqr_bootstrap(tune, populations, contrasts)
    cqr_fit, age_scale = fit_cqr(tune), A.fit_scales(tune, None)
    findings, age_bands = [], []
    for pop, (cal, test) in populations.items():
        intervals = evaluate_cqr(cqr_fit, age_scale, cal, test)
        oracle = evaluate_cqr(cqr_fit, age_scale, cal, test, oracle=True)
        for (method, reference), ci in zip(contrasts, cis[pop]):
            delta_oracle = percent_change(oracle[method][0].mean(), oracle[reference][0].mean())
            findings.append(comparison(ADAPTIVE, pop, method, reference, test, intervals, ci, 0.95, delta_oracle))
        for method in (AGE_CQR, OUTPUT_CQR):
            age_bands.extend(bands(ADAPTIVE, pop, method, test, *intervals[method]))
    return findings, age_bands


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    ensemble_results, age_bands = [], []
    inputs = {model: ensemble(model) for model in dental.MODELS}
    for model, (tune, populations) in inputs.items():
        findings, rows = audit_ensemble(model, tune, populations)
        ensemble_results.extend(findings)
        age_bands.extend(rows)
        print(f"{model} ensemble complete", flush=True)
    write_csv("ensemble.csv", ensemble_results)
    write_csv("bands.csv", age_bands)
    findings, rows = audit_cqr(*inputs[ADAPTIVE])
    write_csv("cqr.csv", findings)
    write_csv("bands.csv", age_bands + rows)


if __name__ == "__main__":
    main()
