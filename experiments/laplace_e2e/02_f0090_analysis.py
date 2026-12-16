"""Notebook 21b -- F0090 end-to-end heteroscedastic NLL baseline, registered analysis (local, CPU).

Applies the frozen interval procedure of ``panocnn/d2/analysis.py`` (F0048 after Amendment 1) and
the registered population rules of F0048 (OpenBHB) and F0049 (dental) to two new arms:

  dental  H1_LAPLACE  ResNeXt-50, ln b + |e| / b end to end, u = s = sqrt(2) b   (experiments/laplace_e2e/01)
  OpenBHB laplace_e2e SFCN,       ln b + |e| / b end to end, u = b               (experiments/brain_mri/02, --runs)

Inputs
  --dental   folder with H1_LAPLACE_s{42,1337,2718}_{val,test,brar}.npz and _brar_age.npy
             (outputs of kernels panocnn-f0090-laplace-nll-s{seed}, downloaded into one folder)
  --mri      folder with D2_laplace_e2e_s{42,1337,2718}/ (output of panocnn-d2-core-laplace-e2e)
  --mri-ref  the F0048 runs folder; its stop-gradient `laplace` arm is reported beside the new one,
             descriptively, so the effect of removing the stop-gradient is visible on the same split

    python experiments/laplace_e2e/02_f0090_analysis.py --dental result/nb21/f0090/f0090/preds \
        --mri result/nb21/d2_e2e/d2_core --out result/nb21/analysis

Refuses to run unless F0090 holds the analysis.py hash and this file's hash. ``--dry-run``
substitutes already-analysed arms (dental B1_DEX, OpenBHB stop-gradient laplace) for the new ones
to exercise the code path without reading any new outcome; its output is not evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT
sys.path.insert(0, str(ROOT))

from panocnn.d2 import analysis as A  # noqa: E402


def _load(name: str, rel: str):
    spec = spec_from_file_location(name, ROOT / rel)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DENTAL = _load("f0049_runner", "experiments/dental_seeds/02_dental_seeds_analysis.py")   # populations, referral
BRAIN = _load("f0048_runner", "experiments/brain_mri/03_d2_analysis.py")              # populations

FINDING = ROOT / "protocols" / "F0090-heteroscedastic-nll-baseline.md"
SEEDS = (42, 1337, 2718)
N_TESTED = 2                                   # Bonferroni family: the dental and the OpenBHB arm
LEVEL = 1 - 0.05 / N_TESTED
POPS = ("internal", "external_E0", "external_E1")
ARMS = {  # arm -> (task, feature, tested)
    "H1_LAPLACE": ("dental", "s", True),
    "laplace_e2e": ("openbhb", "scale", True),
    "laplace_sg": ("openbhb", "scale", False),   # F0048 stop-gradient arm, descriptive reference
}


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_registration() -> None:
    if not FINDING.is_file():
        raise SystemExit(f"register {FINDING.name} before opening any outcome")
    text = FINDING.read_text(encoding="utf-8")
    for path in (ROOT / "panocnn" / "d2" / "analysis.py", Path(__file__).resolve()):
        if sha_lf(path) not in text:
            raise SystemExit(f"{path.name} sha256 {sha_lf(path)} is not frozen in {FINDING.name}")


def dental_run(folder: Path, stem: str) -> dict:
    out = {}
    for sub in ("val", "test", "brar"):
        z = np.load(folder / f"{stem}_{sub}.npz")
        ages = z["age"] if sub != "brar" else np.load(folder / f"{stem}_brar_age.npy")
        out[sub] = DENTAL.table(z, ages)
    return out


def brain_run(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary.get("status") != "done":
        raise SystemExit(f"{run_dir} is not finished")
    return {"summary": summary, **{r: A.read_role(run_dir, r) for r in A.ROLES}}


def collect(dental: Path, mri: Path, mri_ref: Path, dental_stem: str, mri_head: str) -> dict:
    """arm -> list over seeds of (tune, {pop: (cal, test)})."""
    arms = {"H1_LAPLACE": [], "laplace_e2e": [], "laplace_sg": []}
    for seed in SEEDS:
        tune, pops = DENTAL.populations(dental_run(dental, dental_stem.format(seed=seed)))
        arms["H1_LAPLACE"].append((tune, pops))
        for arm, folder, head in (("laplace_e2e", mri, mri_head), ("laplace_sg", mri_ref, "laplace")):
            run = brain_run(folder / f"D2_{head}_s{seed}")
            arms[arm].append((run["tune"], BRAIN.populations(run)))
    return arms


def analyse(arms: dict, out: Path, n_boot: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    point, mech, cmp_rows, band_rows, ref_rows, beta_rows = [], [], [], [], [], []
    calls: dict[str, str] = {}
    for arm, seeds in arms.items():
        task, feat, tested = ARMS[arm]
        halves, covers, triples, ages = {}, {}, {}, {}
        for seed, (tune, pops) in zip(SEEDS, seeds, strict=True):
            sc = A.fit_scales(tune, feat)
            beta_rows.append({"arm": arm, "seed": seed, "beta": sc.beta})
            for pop, (cal, test) in pops.items():
                ref = ages.setdefault((pop, "ids"), test["id"])
                assert np.array_equal(ref, test["id"]), f"{arm} s{seed} {pop}: row order differs"
                ages[pop] = test["a"]
                triples.setdefault(pop, []).append((tune, cal, test))
                mech.append({"arm": arm, "seed": seed, "population": pop, **A.mechanism(test, feat)})
                for alpha in A.ALPHAS:
                    for name, iv in A.intervals(sc, cal, test, alpha).items():
                        halves.setdefault((pop, alpha, name), []).append(iv["half"])
                        covers.setdefault((pop, alpha, name), []).append(iv["cover"])
                if pop in ("internal", "external_E0"):
                    e = np.abs(test["a_hat"] - test["a"])
                    point.append({"arm": arm, "seed": seed, "population": pop, "n": len(e),
                                  "mae": float(e.mean()), "rmse": float(np.sqrt(np.mean(e ** 2))),
                                  "bias": float(np.mean(test["a_hat"] - test["a"])),
                                  "u_median": float(np.median(test[feat]))})
                    for w in DENTAL.WORKLOADS:
                        ref_rows.append({"arm": arm, "seed": seed, "population": pop, "workload": w,
                                         **{k: DENTAL.referral(e, sc(k, test), w) for k in ("age_only", "age+u", "u")},
                                         "oracle": DENTAL.referral(e, e, w)})
        for pop in POPS:
            for alpha in A.ALPHAS:
                base = np.mean(halves[(pop, alpha, "age_only")], axis=0)
                for name in ("abs", "age_only", "u", "age+u"):
                    w = np.mean(halves[(pop, alpha, name)], axis=0)
                    cov = np.mean(covers[(pop, alpha, name)], axis=0)
                    for _, _, tag in A.AGE_BANDS:
                        keep = A.band_of(ages[pop]) == tag
                        if keep.sum() >= A.MIN_BAND_N:
                            band_rows.append({"arm": arm, "population": pop, "alpha": alpha, "scale": name,
                                              "band": tag, "n": int(keep.sum()),
                                              "coverage": float(cov[keep].mean()),
                                              "mean_width": float(2 * w[keep].mean())})
                    ok = A.coverage_guard(float(cov.mean()), alpha)
                    row = {"arm": arm, "task": task, "population": pop, "alpha": alpha, "scale": name,
                           "width_age_only": float(2 * base.mean()), "width": float(2 * w.mean()),
                           "coverage": float(cov.mean()), "coverage_guard": ok}
                    if name in ("abs", "age_only"):
                        cmp_rows.append({**row, "delta_w_pct": float(100 * (w.mean() - base.mean()) / base.mean()),
                                         "reading": "reference"})
                        continue
                    diff = 100 * (w - base) / base.mean()
                    ci = A.pipeline_bootstrap_ci(triples[pop], feat, alpha, name, LEVEL, n_boot=n_boot)
                    orc = (A.oracle_delta(triples[pop], feat, alpha, name, n_boot=n_boot)
                           if name == "age+u" else (float("nan"),) * 3)
                    call = A.classify(ci, ok) if name == "age+u" else "descriptive"
                    primary = tested and name == "age+u" and pop == "internal" and alpha == 0.10
                    if primary:
                        calls[arm] = call
                    cmp_rows.append({**row, "delta_w_pct": float(diff.mean()), "ci_low": ci[0], "ci_high": ci[1],
                                     "ci_level": LEVEL, "oracle_delta_pct": orc[0], "oracle_ci_low": orc[1],
                                     "oracle_ci_high": orc[2],
                                     "reading": call if primary else ("descriptive" if name == "u" or not tested
                                                                      else f"secondary:{call}")})

    if all(v == "no_useful_narrowing" for v in calls.values()):
        final = "age_tracking_survives_e2e_training"
    elif any(v == "useful_narrowing" for v in calls.values()):
        final = "e2e_uncertainty_adds"
    else:
        final = "inconclusive"
    tables = {"point": point, "mechanism": mech, "comparison": cmp_rows, "bands": band_rows,
              "referral": ref_rows, "beta": beta_rows}
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    result = {"finding": "F0090", "analysis_sha256": sha_lf(ROOT / "panocnn" / "d2" / "analysis.py"),
              "runner_sha256": sha_lf(Path(__file__).resolve()), "n_boot": n_boot, "ci_level": LEVEL,
              "readings_internal_90": calls, "reading": final}
    (out / "reading.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "REPORT.md").write_text(report(result, point, mech, cmp_rows, ref_rows, beta_rows), encoding="utf-8")
    return result


def report(result, point, mech, cmp_rows, ref_rows, beta_rows) -> str:
    def mean(rows, key):
        return float(np.mean([r[key] for r in rows]))

    lines = ["# F0090 end-to-end heteroscedastic NLL baseline -- registered analysis", "",
             f"**Reading:** `{result['reading']}` | internal 90% calls: {result['readings_internal_90']} "
             f"| pipeline CI level {LEVEL:.3f}", "",
             "## Point accuracy and feature scale (mean over seeds)", "",
             "| arm | pop | MAE | sd | per seed | median u |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for pop in ("internal", "external_E0"):
            rs = [r for r in point if r["arm"] == arm and r["population"] == pop]
            m = [r["mae"] for r in rs]
            lines.append(f"| {arm} | {pop} | {np.mean(m):.3f} | {np.std(m, ddof=1):.3f} "
                         f"| {', '.join(f'{x:.3f}' for x in m)} | {mean(rs, 'u_median'):.2f} |")
    lines += ["", "## Mechanism (mean over seeds)", "",
              "| arm | pop | R2 log u on quad(a_hat) | rho(|e|,u) | partial rho given a_hat | beta (seeds) |",
              "|---|---|---|---|---|---|"]
    for arm in ARMS:
        betas = ", ".join(f"{r['beta']:+.3f}" for r in beta_rows if r["arm"] == arm)
        for pop in ("internal", "external_E0"):
            rs = [r for r in mech if r["arm"] == arm and r["population"] == pop]
            lines.append(f"| {arm} | {pop} | {mean(rs, 'r2_logu_on_ahat_quadratic'):.3f} "
                         f"| {mean(rs, 'rho_err_u'):+.3f} | {mean(rs, 'partial_rho_err_u_given_ahat'):+.3f} "
                         f"| {betas} |")
    lines += ["", "## Interval width and coverage", "",
              "| arm | pop | alpha | scale | W | Delta_W vs age % | pipeline CI | oracle % [CI] | coverage | reading |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cmp_rows:
        ci = f"[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]" if "ci_low" in r else ""
        orc = "" if np.isnan(r.get("oracle_delta_pct", float("nan"))) else \
            f"{r['oracle_delta_pct']:+.1f} [{r['oracle_ci_low']:+.1f}, {r['oracle_ci_high']:+.1f}]"
        lines.append(f"| {r['arm']} | {r['population']} | {r['alpha']} | {r['scale']} | {r['width']:.2f} "
                     f"| {r['delta_w_pct']:+.1f} | {ci} | {orc} | {r['coverage']:.3f} | {r['reading']} |")
    lines += ["", "## Referral (share of |e| > 5 y captured, mean over seeds)", "",
              "| arm | pop | workload | age-only | age+u | u | oracle |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for pop in ("internal", "external_E0"):
            for w in DENTAL.WORKLOADS:
                rs = [r for r in ref_rows if r["arm"] == arm and r["population"] == pop and r["workload"] == w]
                lines.append(f"| {arm} | {pop} | {int(100 * w)}% | "
                             + " | ".join(f"{mean(rs, k):.1f}" for k in ("age_only", "age+u", "u", "oracle")) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dental", type=Path, default=WS / "result" / "nb21" / "f0090" / "f0090" / "preds")
    ap.add_argument("--mri", type=Path, default=ROOT / "result" / "nb21" / "d2_e2e" / "d2_core")
    ap.add_argument("--mri-ref", type=Path, default=ROOT / "result" / "nb18" / "d2_core")
    ap.add_argument("--out", type=Path, default=WS / "result" / "nb21" / "analysis")
    ap.add_argument("--dry-run", action="store_true",
                    help="substitute B1_DEX and the stop-gradient laplace arm; tests the code path, not evidence")
    ap.add_argument("--boot", type=int, default=A.BOOT_N, help="bootstrap draws (registered: 4000)")
    args = ap.parse_args()
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            for seed in SEEDS:
                src = (DENTAL.SEED42, "B1_DEX") if seed == 42 else (WS / "result" / "nb19" / "s1" / "s1" / "preds",
                                                                    f"B1_DEX_s{seed}")
                for sub in ("val", "test", "brar"):
                    shutil.copy(src[0] / f"{src[1]}_{sub}.npz", fake / f"H1_LAPLACE_s{seed}_{sub}.npz")
                shutil.copy(src[0] / f"{src[1]}_brar_age.npy", fake / f"H1_LAPLACE_s{seed}_brar_age.npy")
            arms = collect(fake, args.mri_ref, args.mri_ref, "H1_LAPLACE_s{seed}", "laplace")
            result = analyse(arms, args.out.parent / (args.out.name + "_DRYRUN_not_evidence"), args.boot)
    else:
        check_registration()
        if args.boot != A.BOOT_N:
            raise SystemExit("the registered analysis uses the frozen number of bootstrap draws")
        arms = collect(args.dental, args.mri, args.mri_ref, "H1_LAPLACE_s{seed}", "laplace_e2e")
        result = analyse(arms, args.out, args.boot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
