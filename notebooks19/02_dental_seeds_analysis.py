"""Notebook 19b -- F0049 registered dental multi-seed analysis (local, CPU).

Applies the frozen interval procedure of ``panocnn/d2/analysis.py`` (F0048 after Amendment 1,
SHA-256 86586fd4...) to the dental heads over training seeds 42, 1337 and 2718.

Inputs
  seed 42         result/nb17/b1_unc/b1_unc/preds/{MODEL}_{val,test,brar}.npz, {MODEL}_brar_age.npy
  seeds 1337/2718 <s1>/{MODEL}_s{seed}_{val,test,brar}.npz, {MODEL}_s{seed}_brar_age.npy
                  (output of kernel panocnn-s1-dental-seeds, notebooks19/01_dental_seeds.py)

    python notebooks19/02_dental_seeds_analysis.py --s1 ../../result/nb19/s1/s1/preds \
        --out ../../result/nb19/analysis

Refuses to run unless F0049 holds both the analysis.py hash and this file's own hash.
``--dry-run`` replaces the new seeds with copies of seed 42 to test the code path without
reading any new outcome. Its output is not evidence and goes to a separate folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from panocnn.d2 import analysis as A  # noqa: E402

MODELS = ("M2_dldl_fixed", "M3_dldl_adaptive", "B1_CORAL", "B1_DEX")
LABEL = {"M2_dldl_fixed": "DLDL fixed", "M3_dldl_adaptive": "DLDL adaptive", "B1_CORAL": "CORAL",
         "B1_DEX": "DEX"}
PRIMARY = "s"                                  # head spread, every head
SECONDARY = {"M3_dldl_adaptive": ("sigma",)}   # learned width, descriptive
SEEDS = (42, 1337, 2718)
TUNE_CAL_SEED = 20261206                       # same SHA-256 halving of val as result/nb17/tmi_cpu
N_HEADS = len(MODELS)                          # Bonferroni family
WORKLOADS = (0.10, 0.20, 0.30)
BIG_ERR = 5.0
SEED42 = WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds"
FINDING = ROOT / "experiments" / "findings" / "F0049-s1-dental-seeds.md"


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_registration() -> None:
    if not FINDING.is_file():
        raise SystemExit(f"register {FINDING.name} before opening any outcome")
    text = FINDING.read_text(encoding="utf-8")
    for path in (ROOT / "panocnn" / "d2" / "analysis.py", Path(__file__).resolve()):
        if sha_lf(path) not in text:
            raise SystemExit(f"{path.name} sha256 {sha_lf(path)} is not frozen in {FINDING.name}")


def table(z: dict, ages: np.ndarray) -> dict[str, np.ndarray]:
    t = {"id": z["ids"].astype(str), "a": ages.astype(float), "a_hat": z["a_hat"].astype(float),
         "s": z["s"].astype(float), "sigma": z["sigma"].astype(float)}
    order = np.argsort(t["id"], kind="stable")          # same patient order in every seed
    return {k: v[order] for k, v in t.items()}


def load(model: str, seed: int, s1: Path) -> dict[str, dict]:
    base, stem = (SEED42, model) if seed == 42 else (s1, f"{model}_s{seed}")
    val = np.load(base / f"{stem}_val.npz")
    test = np.load(base / f"{stem}_test.npz")
    brar = np.load(base / f"{stem}_brar.npz")
    return {"val": table(val, val["age"]), "test": table(test, test["age"]),
            "brar": table(brar, np.load(base / f"{stem}_brar_age.npy"))}


def tune_mask(ids: np.ndarray) -> np.ndarray:
    keys = np.array([hashlib.sha256(f"{TUNE_CAL_SEED}:{i}".encode()).hexdigest() for i in ids])
    m = np.zeros(len(ids), bool)
    m[np.argsort(keys, kind="stable")[: len(ids) // 2]] = True
    return m


def populations(run: dict) -> tuple[dict, dict[str, tuple[dict, dict]]]:
    m = tune_mask(run["val"]["id"])
    tune, cal = A.subset(run["val"], m), A.subset(run["val"], ~m)
    half = A.e1_halves(run["brar"]["id"])
    return tune, {"internal": (cal, run["test"]),
                  "external_E0": (cal, run["brar"]),
                  "external_E1": (A.subset(run["brar"], half), A.subset(run["brar"], ~half))}


def reading(calls: dict[str, str]) -> str:
    """Registered dental reading (F0049) from the four internal 90% head readings."""
    if any(v == "useful_narrowing" for v in calls.values()):
        return "uncertainty_adds"
    if all(v == "no_useful_narrowing" for v in calls.values()):
        return "age_only_sufficient"
    return "inconclusive"


def referral(e: np.ndarray, score: np.ndarray, w: float) -> float:
    k = int(round(w * len(e)))
    big = e > BIG_ERR
    top = np.argsort(-score, kind="stable")[:k]
    return float(100 * big[top].sum() / max(big.sum(), 1))


def analyse(s1: Path, out: Path, n_boot: int) -> dict:
    runs = {(m, s): load(m, s, s1) for m in MODELS for s in SEEDS}
    out.mkdir(parents=True, exist_ok=True)
    point, mech, cmp_rows, band_rows, ref_rows, beta_rows = [], [], [], [], [], []
    halves, covers, triples, ages = {}, {}, {}, {}
    level = 1 - 0.05 / N_HEADS

    for (model, seed), run in runs.items():
        tune, pops = populations(run)
        for feat in (PRIMARY,) + SECONDARY.get(model, ()):
            sc = A.fit_scales(tune, feat)
            beta_rows.append({"model": model, "feature": feat, "seed": seed, "beta": sc.beta})
            for pop, (cal, test) in pops.items():
                ref = ages.setdefault((pop, "ids"), test["id"])
                assert np.array_equal(ref, test["id"]), f"{model} s{seed} {pop}: row order differs"
                ages[pop] = test["a"]
                triples.setdefault((model, feat, pop), []).append((tune, cal, test))
                mech.append({"model": model, "feature": feat, "seed": seed, "population": pop,
                             **A.mechanism(test, feat)})
                for alpha in A.ALPHAS:
                    for name, iv in A.intervals(sc, cal, test, alpha).items():
                        halves.setdefault((model, feat, pop, alpha, name), []).append(iv["half"])
                        covers.setdefault((model, feat, pop, alpha, name), []).append(iv["cover"])
                if feat == PRIMARY and pop in ("internal", "external_E0"):
                    e = np.abs(test["a_hat"] - test["a"])
                    point.append({"model": model, "seed": seed, "population": pop, "n": len(e),
                                  "mae": float(e.mean()), "rmse": float(np.sqrt(np.mean(e ** 2)))})
                    for w in WORKLOADS:
                        ref_rows.append({"model": model, "seed": seed, "population": pop, "workload": w,
                                         "age_only": referral(e, sc("age_only", test), w),
                                         "age+u": referral(e, sc("age+u", test), w),
                                         "u": referral(e, sc("u", test), w),
                                         "oracle": referral(e, e, w)})

    calls: dict[str, str] = {}
    for model in MODELS:
        for feat in (PRIMARY,) + SECONDARY.get(model, ()):
            for pop in ("internal", "external_E0", "external_E1"):
                for alpha in A.ALPHAS:
                    key = (model, feat, pop, alpha)
                    base = np.mean(halves[key + ("age_only",)], axis=0)
                    for name in ("abs", "age_only", "u", "age+u"):
                        w = np.mean(halves[key + (name,)], axis=0)
                        cov = np.mean(covers[key + (name,)], axis=0)
                        for _, _, tag in A.AGE_BANDS:
                            keep = A.band_of(ages[pop]) == tag
                            if keep.sum() >= A.MIN_BAND_N:
                                band_rows.append({"model": model, "feature": feat, "population": pop,
                                                  "alpha": alpha, "scale": name, "band": tag,
                                                  "n": int(keep.sum()), "coverage": float(cov[keep].mean()),
                                                  "mean_width": float(2 * w[keep].mean())})
                        if name in ("abs", "age_only"):
                            continue
                        diff = 100 * (w - base) / base.mean()
                        ci = A.pipeline_bootstrap_ci(triples[(model, feat, pop)], feat, alpha, name, level,
                                                     n_boot=n_boot)
                        orc = (A.oracle_delta(triples[(model, feat, pop)], feat, alpha, name, n_boot=n_boot)
                               if name == "age+u" else (float("nan"),) * 3)
                        ok = A.coverage_guard(float(cov.mean()), alpha)
                        primary = feat == PRIMARY and name == "age+u" and pop == "internal" and alpha == 0.10
                        call = A.classify(ci, ok) if name == "age+u" else "descriptive"
                        if primary:
                            calls[model] = call
                        cmp_rows.append({"model": model, "feature": feat, "population": pop, "alpha": alpha,
                                         "scale": name, "width_age_only": float(2 * base.mean()),
                                         "width": float(2 * w.mean()), "delta_w_pct": float(diff.mean()),
                                         "ci_low": ci[0], "ci_high": ci[1], "ci_level": level,
                                         "oracle_delta_pct": orc[0], "oracle_ci_low": orc[1],
                                         "oracle_ci_high": orc[2], "coverage": float(cov.mean()),
                                         "coverage_guard": ok,
                                         "reading": call if primary else ("descriptive" if name == "u"
                                                                          else f"secondary:{call}")})

    final = reading(calls)
    tables = {"point": point, "mechanism": mech, "comparison": cmp_rows, "bands": band_rows,
              "referral": ref_rows, "beta": beta_rows}
    for name, rows in tables.items():
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    result = {"finding": "F0049", "analysis_sha256": sha_lf(ROOT / "panocnn" / "d2" / "analysis.py"),
              "runner_sha256": sha_lf(Path(__file__).resolve()), "n_boot": n_boot,
              "head_readings_internal_90": calls, "dental_reading": final}
    (out / "reading.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["# F0049 dental multi-seed -- registered analysis", "", f"**Dental reading:** `{final}`", "",
             "| head | u | pop | alpha | scale | W age-only | W | Delta_W % | pipeline CI | oracle % [CI] "
             "| coverage | reading |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cmp_rows:
        orc = "" if np.isnan(r["oracle_delta_pct"]) else \
            f"{r['oracle_delta_pct']:+.1f} [{r['oracle_ci_low']:+.1f}, {r['oracle_ci_high']:+.1f}]"
        lines.append(f"| {LABEL[r['model']]} | {r['feature']} | {r['population']} | {r['alpha']} | {r['scale']} "
                     f"| {r['width_age_only']:.2f} | {r['width']:.2f} | {r['delta_w_pct']:+.1f} "
                     f"| [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] | {orc} | {r['coverage']:.3f} "
                     f"| {r['reading']} |")
    lines += ["", "## Mechanism (mean over seeds)", "",
              "| head | u | pop | R2 quad | rho(|e|,u) | partial rho | beta (seeds) |", "|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for feat in (PRIMARY,) + SECONDARY.get(model, ()):
            betas = [r["beta"] for r in beta_rows if r["model"] == model and r["feature"] == feat]
            for pop in ("internal", "external_E0"):
                rs = [r for r in mech if r["model"] == model and r["feature"] == feat and r["population"] == pop]
                lines.append(f"| {LABEL[model]} | {feat} | {pop} "
                             f"| {np.mean([r['r2_logu_on_ahat_quadratic'] for r in rs]):.3f} "
                             f"| {np.mean([r['rho_err_u'] for r in rs]):+.3f} "
                             f"| {np.mean([r['partial_rho_err_u_given_ahat'] for r in rs]):+.3f} "
                             f"| {', '.join(f'{b:+.3f}' for b in betas)} |")
    lines += ["", "## Point accuracy", "", "| head | pop | MAE mean | sd | per seed |", "|---|---|---|---|---|"]
    for model in MODELS:
        for pop in ("internal", "external_E0"):
            m = [r["mae"] for r in point if r["model"] == model and r["population"] == pop]
            lines.append(f"| {LABEL[model]} | {pop} | {np.mean(m):.3f} | {np.std(m, ddof=1):.3f} "
                         f"| {', '.join(f'{x:.3f}' for x in m)} |")
    lines += ["", "## Referral (share of |e| > 5 y captured, mean over seeds)", "",
              "| head | pop | workload | age-only | age+u | u | oracle |", "|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for pop in ("internal", "external_E0"):
            for w in WORKLOADS:
                rs = [r for r in ref_rows if r["model"] == model and r["population"] == pop and r["workload"] == w]
                lines.append(f"| {LABEL[model]} | {pop} | {int(100 * w)}% | "
                             + " | ".join(f"{np.mean([r[k] for r in rs]):.1f}" for k in ("age_only", "age+u", "u", "oracle"))
                             + " |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s1", type=Path, default=WS / "result" / "nb19" / "s1" / "s1" / "preds")
    ap.add_argument("--out", type=Path, default=WS / "result" / "nb19" / "analysis")
    ap.add_argument("--dry-run", action="store_true",
                    help="copy seed 42 into the new seeds to test the code path; not evidence")
    ap.add_argument("--boot", type=int, default=A.BOOT_N, help="bootstrap draws (registered: 4000)")
    args = ap.parse_args()
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            for model in MODELS:
                for seed in SEEDS[1:]:
                    for sub in ("val", "test", "brar"):
                        shutil.copy(SEED42 / f"{model}_{sub}.npz", fake / f"{model}_s{seed}_{sub}.npz")
                    shutil.copy(SEED42 / f"{model}_brar_age.npy", fake / f"{model}_s{seed}_brar_age.npy")
            result = analyse(fake, args.out.parent / (args.out.name + "_DRYRUN_not_evidence"), args.boot)
    else:
        check_registration()
        if args.boot != A.BOOT_N:
            raise SystemExit("the registered analysis uses the frozen number of bootstrap draws")
        result = analyse(args.s1, args.out, args.boot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
