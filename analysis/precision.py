"""Read-only check of the seven internal width comparisons and their precision.

Run from any directory with Python, NumPy and SciPy. Reuses the frozen analysis
and the manuscript's prediction loaders. Prints aggregate statistics only.
"""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PLAN = Path(__file__).resolve().parent
sys.path.insert(0, str(PLAN))
from sensitivity import A, CODE, WS, load_cases  # noqa: E402


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def dental_groups(tune, cal):
    groups = {row["id"]: row["group"] for row in read_rows(WS / "result/nb8/patient_groups.csv")}
    split = read_rows(WS / "result/splits/protocolA_seed42_val0.1_test0.1_q5.csv")
    roles = {row["id"]: row["subset"] for row in split}
    for name, table in (("tune", tune), ("cal", cal)):
        for image_id in table["id"]:
            assert roles[image_id] == "val"
            roles[image_id] = name
    assert set(roles) == set(groups) and "val" not in roles.values()
    members = defaultdict(list)
    for image_id, group in groups.items():
        members[group].append(roles[image_id])
    repeated = [values for values in members.values() if len(values) > 1]
    crossing = [values for values in repeated if len(set(values)) > 1]
    counts = Counter(role for values in crossing for role in values)
    print(f"Inferred repeat groups: {len(repeated)} ({sum(map(len, repeated))} images).")
    print(f"Cross-role groups: {len(crossing)}. Images by role: {dict(sorted(counts.items()))}.")
    # Hold checkpoints fixed. Exclude every cross-role group and retain the
    # lowest image ID of each other group, without selecting on model errors.
    first = {}
    for image_id in sorted(roles):
        group = groups[image_id]
        if len(set(members[group])) == 1:
            first.setdefault(group, image_id)
    return set(first.values())


def width_delta(triples, feature, indices):
    base, augmented = A._seed_mean_widths(triples, feature, 0.10, "age+u", *indices)
    return 100 * (augmented / base - 1)


def check_observed_intervals(triples, feature, row):
    """Independent fit from the manuscript equations, using the historical role loader."""
    results = []
    for tune, cal, test in triples:
        age_fit, age_cal, age_test = (tab["a_hat"] for tab in (tune, cal, test))
        error_fit, error_cal, error_test = (np.abs(tab["a_hat"] - tab["a"]) for tab in (tune, cal, test))
        log_u = [np.log(np.maximum(tab[feature], 1e-6)) for tab in (tune, cal, test)]
        poly = np.polynomial.Polynomial.fit
        age_scale = poly(age_fit, error_fit, 2)
        trend = poly(age_fit, log_u[0], 2)
        residual = [u - trend(ages) for u, ages in zip(log_u, (age_fit, age_cal, age_test))]
        z = [(r - residual[0].mean()) / (residual[0].std() + 1e-9) for r in residual]
        scale_fit, scale_cal, scale_test = (np.maximum(age_scale(ages), 0.5)
                                            for ages in (age_fit, age_cal, age_test))
        target = np.log(np.maximum(error_fit, 0.1) / scale_fit)
        beta = np.linalg.lstsq(np.column_stack((np.ones(len(target)), z[0])), target, rcond=None)[0][1]
        scales = [(scale_cal, scale_test),
                  (scale_cal * np.exp(np.clip(beta * z[1], -1.5, 1.5)),
                   scale_test * np.exp(np.clip(beta * z[2], -1.5, 1.5)))]
        k = math.ceil((len(cal["a"]) + 1) * 0.90) - 1
        half = [np.partition(error_cal / cal_scale, k)[k] * test_scale for cal_scale, test_scale in scales]
        results.append([2 * half[0].mean(), 2 * half[1].mean(), np.mean(error_test <= half[1])])
    observed = np.mean(results, axis=0)
    expected = [float(row[key]) for key in ("width_age_only", "width", "coverage")]
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-8)
    return observed[2]


def role_variability(triples, feature, n_draws):
    sizes = [len(table["a"]) for table in triples[0]]
    rng = np.random.default_rng(71031)
    fixed = [np.arange(n) for n in sizes]
    values = np.empty((n_draws, 4))
    for draw in range(n_draws):
        sample = [rng.integers(0, n, n) for n in sizes]
        for role in range(3):
            indices = fixed.copy()
            indices[role] = sample[role]
            values[draw, role] = width_delta(triples, feature, indices)
        values[draw, 3] = width_delta(triples, feature, sample)
    return values.std(axis=0, ddof=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=1000, help="draws for each precision diagnostic")
    parser.add_argument("--verify-ci", action="store_true", help="also rerun the 4,000 registered draws")
    parser.add_argument("--repeat-sensitivity", action="store_true",
                        help="rerun dental intervals after filtering inferred groups")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    dental = read_rows(WS / "result/nb19/analysis/comparison.csv")
    brain = read_rows(CODE / "result/nb18/d2_analysis/comparison.csv")
    model_keys = {"DLDL fixed": "M2_dldl_fixed", "DLDL adaptive": "M3_dldl_adaptive",
                  "CORAL": "B1_CORAL", "DEX": "B1_DEX"}
    brain_keys = {"DLDL fixed": "dldl", "DLDL adaptive": "adaptive", "Laplace": "laplace"}
    rows_checked = 0
    eligible_ids = set()
    for task, head, feature, level, seeds in load_cases():
        if feature == "sigma":
            continue
        triples = [(t, *populations["internal"]) for t, populations in seeds]
        for role in zip(*triples):
            assert len(set(role[0]["id"])) == len(role[0]["id"])
            for table in role[1:]:
                np.testing.assert_array_equal(role[0]["id"], table["id"])
                np.testing.assert_array_equal(role[0]["a"], table["a"])
        if task == "Dental":
            rows = [r for r in dental if r["model"] == model_keys[head] and r["feature"] == feature]
        else:
            rows = [r for r in brain if r["head"] == brain_keys[head]]
        (row,) = [r for r in rows if r["population"] == "internal" and
                  float(r["alpha"]) == 0.10 and r["scale"] == "age+u"]
        if rows_checked == 0:
            eligible_ids = dental_groups(*triples[0][:2])
        delta = width_delta(triples, feature, (None, None, None))
        np.testing.assert_allclose(delta, float(row["delta_w_pct"]), atol=1e-8)
        lo, hi = float(row["ci_low"]), float(row["ci_high"])
        coverage = check_observed_intervals(triples, feature, row)
        assert A.classify((lo, hi), A.coverage_guard(coverage, 0.10)) == row["reading"]
        if args.verify_ci:
            ci = A.pipeline_bootstrap_ci(triples, feature, 0.10, "age+u", level)
            np.testing.assert_allclose(ci, (lo, hi), atol=1e-8)
        sd = role_variability(triples, feature, args.draws)
        summary = " / ".join(f"{s:.2f}" for s in sd)
        print(f"{task} {head}: {delta:+.2f}% [{lo:+.2f}, {hi:+.2f}]. "
              f"SD in pp (tune / cal / test / joint): {summary}", flush=True)
        if task == "Dental" and args.repeat_sensitivity:
            filtered = [tuple(A.subset(table, [key in eligible_ids for key in table["id"]])
                              for table in roles) for roles in triples]
            sizes = [len(table["id"]) for table in filtered[0]]
            effect = width_delta(filtered, feature, (None, None, None))
            ci = A.pipeline_bootstrap_ci(filtered, feature, 0.10, "age+u", level)
            print(f"  Group-filtered sensitivity {sizes}: {effect:+.2f}% [{ci[0]:+.2f}, {ci[1]:+.2f}].",
                  flush=True)
        rows_checked += 1
    assert rows_checked == 7


if __name__ == "__main__":
    main()
