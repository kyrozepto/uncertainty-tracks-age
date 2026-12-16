"""Notebook 18d -- F0048 registered D2 analysis (local, CPU, seconds).

Reads the 12 finished D2 core runs (4 heads x seeds 42/1337/2718) downloaded from the
`panocnn-d2-core*` kernels and applies the analysis frozen in
`experiments/findings/F0048-d2-openbhb-replication.md` / `panocnn/d2/analysis.py`.

    python notebooks18/03_d2_analysis.py --runs result/nb18/d2_core --out result/nb18/d2_analysis

Refuses to run if F0048 is missing or its frozen analysis hash does not match the analysis code
(edit the code -> the registration must be amended first, openly).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panocnn.d2 import analysis as A  # noqa: E402

HEADS = ("scalar", "dldl", "adaptive", "laplace")
SEEDS = (42, 1337, 2718)
FINDING = ROOT / "experiments" / "findings" / "F0048-d2-openbhb-replication.md"


def analysis_hash() -> str:
    """SHA-256 of analysis.py with LF line endings (git autocrlf must not change the frozen hash)."""
    code = (ROOT / "panocnn" / "d2" / "analysis.py").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(code).hexdigest()


def check_registration() -> None:
    if not FINDING.is_file():
        raise SystemExit(f"register {FINDING.name} before opening test outcomes")
    text = FINDING.read_text(encoding="utf-8")
    h = analysis_hash()
    if h not in text:
        raise SystemExit(f"panocnn/d2/analysis.py sha256 {h} is not the one frozen in {FINDING.name}")


def load(runs: Path) -> dict[tuple[str, int], dict[str, dict]]:
    out = {}
    for head in HEADS:
        for seed in SEEDS:
            d = runs / f"D2_{head}_s{seed}"
            summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
            if summary.get("status") != "done":
                raise SystemExit(f"{d} is not finished")
            out[(head, seed)] = {"summary": summary, **{r: A.read_role(d, r) for r in A.ROLES}}
    return out


def populations(run: dict) -> dict[str, tuple[dict, dict]]:
    """name -> (calibration table, evaluation table)."""
    ext = run["external_test"]
    half = A.e1_halves(ext["id"])
    return {"internal": (run["cal"], run["internal_test"]),
            "external_E0": (run["cal"], ext),
            "external_E1": (A.subset(ext, half), A.subset(ext, ~half))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "result" / "nb18" / "d2_core")
    ap.add_argument("--out", type=Path, default=ROOT / "result" / "nb18" / "d2_analysis")
    args = ap.parse_args()
    check_registration()
    runs = load(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)

    point_rows, conf_rows, band_rows, cmp_rows, mech_rows, system_rows = [], [], [], [], [], []
    calls: dict[str, str] = {}
    # per-case half-widths: (head, pop, alpha, scale) -> list over seeds
    halves: dict[tuple, list[np.ndarray]] = {}
    # (head, pop) -> [(tune, cal, eval) per seed], for the Amendment 1 pipeline bootstrap
    triples: dict[tuple, list[tuple[dict, dict, dict]]] = {}
    covers: dict[tuple, list[np.ndarray]] = {}
    ages: dict[str, np.ndarray] = {}

    for (head, seed), run in runs.items():
        feature = A.PRIMARY_FEATURE.get(head)
        sc = A.fit_scales(run["tune"], feature)
        for pop, (cal, test) in populations(run).items():
            ref_ids = ages.setdefault(f"{pop}_ids", test["id"])
            assert np.array_equal(ref_ids, test["id"]), f"row order differs for {head} s{seed} {pop}"
            for role, tab in (("tune", run["tune"]), (f"{pop}_cal", cal)):   # paired pipeline bootstrap
                ref = ages.setdefault(f"{role}_ids", tab["id"])
                assert np.array_equal(ref, tab["id"]), f"row order differs for {head} s{seed} {role}"
            ages[pop] = test["a"]
            triples.setdefault((head, pop), []).append((run["tune"], cal, test))
            e = np.abs(test["a_hat"] - test["a"])
            point_rows.append({"head": head, "seed": seed, "population": pop, "n": len(e),
                               "mae": float(e.mean()), "rmse": float(np.sqrt(np.mean(e**2))),
                               "bias": float(np.mean(test["a_hat"] - test["a"])),
                               "best_epoch": run["summary"]["best_epoch"]})
            for feat in ([feature] if feature else []) + list(A.SECONDARY_FEATURES.get(head, ())):
                mech_rows.append({"head": head, "seed": seed, "population": pop, "feature": feat,
                                  **A.mechanism(test, feat)})
            for alpha in A.ALPHAS:
                for name, iv in A.intervals(sc, cal, test, alpha).items():
                    halves.setdefault((head, pop, alpha, name), []).append(iv["half"])
                    covers.setdefault((head, pop, alpha, name), []).append(iv["cover"])
                    conf_rows.append({"head": head, "seed": seed, "population": pop, "alpha": alpha,
                                      "scale": name, "q": float(iv["q"]), "coverage": float(iv["cover"].mean()),
                                      "mean_width": float(2 * iv["half"].mean()),
                                      "coverage_60plus": float(iv["cover"][test["a"] >= 60].mean())
                                      if (test["a"] >= 60).any() else float("nan"),
                                      "beta": sc.beta if name == "age+u" else float("nan")})

    level = 1 - 0.05 / A.N_TESTED_HEADS  # Bonferroni two-sided level => one-sided 0.025/3 per bound
    for head in HEADS:
        for pop in ("internal", "external_E0", "external_E1"):
            for alpha in A.ALPHAS:
                base = np.mean(halves[(head, pop, alpha, "age_only")], axis=0)
                for name in ("abs", "age_only", "u", "age+u"):
                    if (head, pop, alpha, name) not in halves:
                        continue
                    w = np.mean(halves[(head, pop, alpha, name)], axis=0)
                    cov = np.mean(covers[(head, pop, alpha, name)], axis=0)
                    for _, _, tag in A.AGE_BANDS:
                        keep = A.band_of(ages[pop]) == tag
                        if keep.sum() >= A.MIN_BAND_N:
                            band_rows.append({"head": head, "population": pop, "alpha": alpha, "scale": name,
                                              "band": tag, "n": int(keep.sum()),
                                              "coverage": float(cov[keep].mean()),
                                              "mean_width": float(2 * w[keep].mean())})
                    if name in ("abs", "age_only"):
                        continue
                    diff = 100 * (w - base) / base.mean()
                    ci_test_only = A.bootstrap_ci(diff, level)        # as registered, reported only
                    feat = A.PRIMARY_FEATURE[head]
                    ci = A.pipeline_bootstrap_ci(triples[(head, pop)], feat, alpha, name, level)  # Amendment 1
                    orc = A.oracle_delta(triples[(head, pop)], feat, alpha, name) if name == "age+u" \
                        else (float("nan"),) * 3
                    n_cov = int(round(cov.mean() * len(cov)))
                    ok = A.coverage_guard(float(cov.mean()), alpha)
                    call = A.classify(ci, ok) if name == "age+u" else "descriptive"
                    if name == "age+u" and pop == "internal" and alpha == 0.10:
                        calls[head] = call
                    cmp_rows.append({"head": head, "population": pop, "alpha": alpha, "scale": name,
                                     "width_age_only": float(2 * base.mean()), "width": float(2 * w.mean()),
                                     "delta_w_pct": float(diff.mean()), "ci_low": ci[0], "ci_high": ci[1],
                                     "ci_level": level, "ci_test_only_low": ci_test_only[0],
                                     "ci_test_only_high": ci_test_only[1], "oracle_delta_pct": orc[0],
                                     "oracle_ci_low": orc[1], "oracle_ci_high": orc[2],
                                     "coverage": float(cov.mean()),
                                     "coverage_cp_lower": A.coverage_lower(n_cov, len(cov)),
                                     "coverage_guard": ok, "reading": call})
        # whole-system: each head's best scale vs the scalar head's age-only interval (secondary)
        for pop in ("internal", "external_E0", "external_E1"):
            ref = np.mean(halves[("scalar", pop, 0.10, "age_only")], axis=0)
            name = "age+u" if (head, pop, 0.10, "age+u") in halves else "age_only"
            w = np.mean(halves[(head, pop, 0.10, name)], axis=0)
            diff = 100 * (w - ref) / ref.mean()
            ci = A.bootstrap_ci(diff, 0.95)
            system_rows.append({"head": head, "scale": name, "population": pop, "alpha": 0.10,
                                "delta_vs_scalar_age_only_pct": float(diff.mean()),
                                "ci_low": ci[0], "ci_high": ci[1]})

    reading = A.d2_reading(calls)
    tables = {"point": point_rows, "conformal": conf_rows, "bands": band_rows, "comparison": cmp_rows,
              "mechanism": mech_rows, "system": system_rows}
    for name, rows in tables.items():
        with open(args.out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    result = {"finding": "F0048", "analysis_sha256": analysis_hash(), "head_readings_internal_90": calls,
              "d2_reading": reading}
    (args.out / "reading.json").write_text(json.dumps(result, indent=2))

    lines = ["# F0048 D2 OpenBHB -- registered analysis", "", f"**D2 reading:** `{reading}`", "",
             "CI = Amendment 1 pipeline bootstrap (tune+cal+eval). The test-only CI as registered and the "
             "coverage-matched oracle change are reported alongside.", "",
             "| head | pop | alpha | scale | W age-only | W | Delta_W % | CI | CI test-only | oracle % [CI] "
             "| coverage | guard | reading |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cmp_rows:
        orc = "" if np.isnan(r["oracle_delta_pct"]) else \
            f"{r['oracle_delta_pct']:+.1f} [{r['oracle_ci_low']:+.1f}, {r['oracle_ci_high']:+.1f}]"
        lines.append(f"| {r['head']} | {r['population']} | {r['alpha']} | {r['scale']} | {r['width_age_only']:.2f} "
                     f"| {r['width']:.2f} | {r['delta_w_pct']:+.1f} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] "
                     f"| [{r['ci_test_only_low']:+.1f}, {r['ci_test_only_high']:+.1f}] | {orc} "
                     f"| {r['coverage']:.3f} | {r['coverage_guard']} | {r['reading']} |")
    lines += ["", "## Point accuracy (mean over seeds)", "", "| head | pop | MAE | sd |", "|---|---|---|---|"]
    for head in HEADS:
        for pop in ("internal", "external_E0"):
            m = [r["mae"] for r in point_rows if r["head"] == head and r["population"] == pop]
            lines.append(f"| {head} | {pop} | {np.mean(m):.3f} | {np.std(m, ddof=1):.3f} |")
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
