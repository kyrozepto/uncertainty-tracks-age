"""Notebook 22b -- F0091 dental retraining with an isolated calibration split, registered analysis (local, CPU).

Applies the frozen interval procedure of ``panocnn/d2/analysis.py`` (F0048 after Amendment 1, SHA-256
86586fd4...) to the five dental heads of the paper, twice, on the same test images:

  leaky     the published fits. Checkpoints were selected on all 520 validation images, and the
            analyses then halved those images into tune and calibration (TUNE_CAL_SEED 20261206).
  isolated  the F0091 refits (experiments/dental_isolated_calibration/01). Checkpoint selection and scale fitting read the tune
            half only. The calibration half is subset ``calib`` and never reached training or
            selection. The pixel-audit person groups keep each person in one subset.

Inputs
  --iso      folder with ISO_{HEAD}_s{seed}_{val,calib,test,brar}.npz and _brar_age.npy
             (outputs of kernels panocnn-f0091-isolated-calib-s{seed}, downloaded into one folder)
  leaky      read from the folders the paper used: result/nb17/b1_unc (seed 42 M2, M3, CORAL, DEX),
             result/nb19/s1 (seeds 1337 and 2718 of the same) and result/nb21/f0090 (Laplace).

    python experiments/dental_isolated_calibration/02_isolated_calibration_analysis.py --iso result/nb22/f0091/f0091/preds \
        --out result/nb22/analysis

Registered reading (F0091), from the isolated arm only:
  leakage_immaterial  no head reads useful_narrowing at internal 90%, and the age-only interval of
                      every head covers at least 0.875 of the internal test set (mean over seeds)
  leakage_material    otherwise
The leaky arm, the paired differences and the external populations are descriptive.

Refuses to run unless F0091 holds the analysis.py hash and this file's hash. ``--dry-run`` feeds the
leaky predictions in as if they were the isolated ones (calibration = the leaky calibration half) to
exercise the code path without reading any new outcome. Its output is not evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT

import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from panocnn.d2 import analysis as A  # noqa: E402


def _load(name: str, rel: str):
    spec = spec_from_file_location(name, ROOT / rel)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DENTAL = _load("f0049_runner", "experiments/dental_seeds/02_dental_seeds_analysis.py")   # table, tune_mask, referral

FINDING = ROOT / "protocols" / "F0091-isolated-calibration.md"
HEADS = ("M2", "M3", "CORAL", "DEX", "LAPLACE")
LABEL = {"M2": "DLDL fixed", "M3": "DLDL adaptive", "CORAL": "CORAL", "DEX": "DEX", "LAPLACE": "Laplace e2e"}
LEAKY_STEM = {"M2": "M2_dldl_fixed", "M3": "M3_dldl_adaptive", "CORAL": "B1_CORAL", "DEX": "B1_DEX",
              "LAPLACE": "H1_LAPLACE"}
SEEDS = (42, 1337, 2718)
FEATURE = "s"
N_HEADS = len(HEADS)                       # Bonferroni family of the registered reading
LEVEL = 1 - 0.05 / N_HEADS
GUARD = 0.875
POPS = ("internal", "external_E0", "external_E1")
B1_UNC = WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds"
S1 = WS / "result" / "nb19" / "s1" / "s1" / "preds"
F0090 = WS / "result" / "nb21" / "f0090" / "f0090" / "preds"


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_registration() -> None:
    if not FINDING.is_file():
        raise SystemExit(f"register {FINDING.name} before opening any outcome")
    text = FINDING.read_text(encoding="utf-8")
    for path in (ROOT / "panocnn" / "d2" / "analysis.py", Path(__file__).resolve()):
        if sha_lf(path) not in text:
            raise SystemExit(f"{path.name} sha256 {sha_lf(path)} is not frozen in {FINDING.name}")


def _tab(path: Path, ages: np.ndarray | None = None) -> dict:
    z = np.load(path)
    return DENTAL.table(z, z["age"] if ages is None else ages)


def leaky_run(head: str, seed: int) -> dict:
    stem = LEAKY_STEM[head]
    if head == "LAPLACE":
        base, stem = F0090, f"{stem}_s{seed}"
    elif seed == 42:
        base = B1_UNC
    else:
        base, stem = S1, f"{stem}_s{seed}"
    val = _tab(base / f"{stem}_val.npz")
    m = DENTAL.tune_mask(val["id"])
    return {"tune": A.subset(val, m), "cal": A.subset(val, ~m), "test": _tab(base / f"{stem}_test.npz"),
            "brar": _tab(base / f"{stem}_brar.npz", np.load(base / f"{stem}_brar_age.npy"))}


def iso_run(folder: Path, head: str, seed: int) -> dict:
    stem = folder / f"ISO_{head}_s{seed}"
    return {"tune": _tab(Path(f"{stem}_val.npz")), "cal": _tab(Path(f"{stem}_calib.npz")),
            "test": _tab(Path(f"{stem}_test.npz")),
            "brar": _tab(Path(f"{stem}_brar.npz"), np.load(f"{stem}_brar_age.npy"))}


def check_partitions(leaky: dict, iso: dict) -> dict:
    """The isolated partitions are the leaky ones less the pixel-audit duplicates, nothing else."""
    same_cal = np.array_equal(leaky["cal"]["id"], iso["cal"]["id"])
    same_test = np.array_equal(leaky["test"]["id"], iso["test"]["id"])
    same_brar = np.array_equal(leaky["brar"]["id"], iso["brar"]["id"])
    tune_sub = set(iso["tune"]["id"]) <= set(leaky["tune"]["id"])
    if not (same_cal and same_test and same_brar and tune_sub):
        raise SystemExit(f"partitions differ beyond the audit: cal {same_cal} test {same_test} "
                         f"brar {same_brar} tune subset {tune_sub}")
    return {"n_tune": len(iso["tune"]["id"]), "n_cal": len(iso["cal"]["id"]), "n_test": len(iso["test"]["id"]),
            "dropped_tune": sorted(set(leaky["tune"]["id"]) - set(iso["tune"]["id"]))}


def populations(run: dict) -> dict[str, tuple[dict, dict]]:
    half = A.e1_halves(run["brar"]["id"])
    return {"internal": (run["cal"], run["test"]), "external_E0": (run["cal"], run["brar"]),
            "external_E1": (A.subset(run["brar"], half), A.subset(run["brar"], ~half))}


def analyse_arm(runs: dict, n_boot: int) -> tuple[list, list, list, dict]:
    """runs: (head, seed) -> run. Returns comparison rows, point rows, mechanism rows, internal calls."""
    cmp_rows, point, mech, calls = [], [], [], {}
    for head in HEADS:
        triples: dict[str, list] = {}
        halves: dict[tuple, list] = {}
        covers: dict[tuple, list] = {}
        for seed in SEEDS:
            run = runs[(head, seed)]
            sc = A.fit_scales(run["tune"], FEATURE)
            for pop, (cal, test) in populations(run).items():
                triples.setdefault(pop, []).append((run["tune"], cal, test))
                mech.append({"head": head, "seed": seed, "population": pop, **A.mechanism(test, FEATURE)})
                for alpha in A.ALPHAS:
                    for name, iv in A.intervals(sc, cal, test, alpha).items():
                        halves.setdefault((pop, alpha, name), []).append(iv["half"])
                        covers.setdefault((pop, alpha, name), []).append(iv["cover"])
                if pop in ("internal", "external_E0"):
                    e = np.abs(test["a_hat"] - test["a"])
                    point.append({"head": head, "seed": seed, "population": pop, "n": len(e),
                                  "mae": float(e.mean())})
        for pop in POPS:
            for alpha in A.ALPHAS:
                base = np.mean(halves[(pop, alpha, "age_only")], axis=0)
                cov_age = float(np.mean(covers[(pop, alpha, "age_only")]))
                for name in ("age_only", "age+u"):
                    w = np.mean(halves[(pop, alpha, name)], axis=0)
                    cov = float(np.mean(covers[(pop, alpha, name)]))
                    row = {"head": head, "population": pop, "alpha": alpha, "scale": name,
                           "width": float(2 * w.mean()), "coverage": cov,
                           "delta_w_pct": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                           "reading": "descriptive"}
                    if name == "age+u":
                        diff = 100 * (w - base) / base.mean()
                        ci = A.pipeline_bootstrap_ci(triples[pop], FEATURE, alpha, name, LEVEL, n_boot=n_boot)
                        call = A.classify(ci, A.coverage_guard(cov, alpha))
                        row.update(delta_w_pct=float(diff.mean()), ci_low=ci[0], ci_high=ci[1], reading=call)
                        if pop == "internal" and alpha == 0.10:
                            calls[head] = {"reading": call, "age_only_coverage": cov_age}
                    cmp_rows.append(row)
    return cmp_rows, point, mech, calls


def reading(calls: dict) -> str:
    narrow = any(c["reading"] == "useful_narrowing" for c in calls.values())
    undercover = any(c["age_only_coverage"] < GUARD for c in calls.values())
    return "leakage_material" if (narrow or undercover) else "leakage_immaterial"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyse(iso_folder: Path | None, out: Path, n_boot: int, dry_run: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    leaky = {(h, s): leaky_run(h, s) for h in HEADS for s in SEEDS}
    iso = dict(leaky) if dry_run else {(h, s): iso_run(iso_folder, h, s) for h in HEADS for s in SEEDS}
    parts = {f"{h}_s{s}": check_partitions(leaky[(h, s)], iso[(h, s)]) for h in HEADS for s in SEEDS}

    arms = {}
    for arm, runs in (("leaky", leaky), ("isolated", iso)):
        cmp_rows, point, mech, calls = analyse_arm(runs, n_boot)
        for rows in (cmp_rows, point, mech):
            for r in rows:
                r["arm"] = arm
        arms[arm] = (cmp_rows, point, mech, calls)
    for i, name in enumerate(("comparison", "point", "mechanism")):
        write_csv(out / f"{name}.csv", arms["leaky"][i] + arms["isolated"][i])

    final = reading(arms["isolated"][3])
    result = {"finding": "F0091", "analysis_sha256": sha_lf(ROOT / "panocnn" / "d2" / "analysis.py"),
              "runner_sha256": sha_lf(Path(__file__).resolve()), "n_boot": n_boot, "ci_level": LEVEL,
              "dry_run": dry_run, "partitions": parts,
              "internal_90_leaky": arms["leaky"][3], "internal_90_isolated": arms["isolated"][3],
              "reading": final}
    (out / "reading.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["# F0091 isolated calibration -- registered analysis", "", f"**Reading:** `{final}`", "",
             "## Internal 90%, age+u vs age-only (mean over seeds)", "",
             "| head | arm | MAE | W age-only | cov age-only | W age+u | cov age+u | Delta_W % | CI | reading |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for head in HEADS:
        for arm in ("leaky", "isolated"):
            cmp_rows, point, _, _ = arms[arm]
            mae = np.mean([r["mae"] for r in point if r["head"] == head and r["population"] == "internal"])
            ao, au = (next(r for r in cmp_rows if r["head"] == head and r["population"] == "internal"
                           and r["alpha"] == 0.10 and r["scale"] == s) for s in ("age_only", "age+u"))
            lines.append(f"| {LABEL[head]} | {arm} | {mae:.3f} | {ao['width']:.2f} | {ao['coverage']:.3f} "
                         f"| {au['width']:.2f} | {au['coverage']:.3f} | {au['delta_w_pct']:+.1f} "
                         f"| [{au['ci_low']:+.1f}, {au['ci_high']:+.1f}] | {au['reading']} |")
    lines += ["", "## All populations and levels", "",
              "| head | arm | pop | alpha | scale | W | coverage | Delta_W % | CI | reading |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ("leaky", "isolated"):
        for r in arms[arm][0]:
            ci = "" if np.isnan(r["ci_low"]) else f"[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]"
            dw = "" if np.isnan(r["delta_w_pct"]) else f"{r['delta_w_pct']:+.1f}"
            lines.append(f"| {LABEL[r['head']]} | {arm} | {r['population']} | {r['alpha']} | {r['scale']} "
                         f"| {r['width']:.2f} | {r['coverage']:.3f} | {dw} | {ci} | {r['reading']} |")
    lines += ["", "## Mechanism, internal (mean over seeds)", "",
              "| head | arm | R2 quad | partial rho |", "|---|---|---|---|"]
    for head in HEADS:
        for arm in ("leaky", "isolated"):
            rs = [r for r in arms[arm][2] if r["head"] == head and r["population"] == "internal"]
            lines.append(f"| {LABEL[head]} | {arm} | {np.mean([r['r2_logu_on_ahat_quadratic'] for r in rs]):.3f} "
                         f"| {np.mean([r['partial_rho_err_u_given_ahat'] for r in rs]):+.3f} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", type=Path, default=WS / "result" / "nb22" / "f0091" / "f0091" / "preds")
    ap.add_argument("--out", type=Path, default=WS / "result" / "nb22" / "analysis")
    ap.add_argument("--dry-run", action="store_true", help="leaky predictions as both arms; not evidence")
    ap.add_argument("--boot", type=int, default=A.BOOT_N, help="bootstrap draws (registered: 4000)")
    args = ap.parse_args()
    if args.dry_run:
        out = args.out.parent / (args.out.name + "_DRYRUN_not_evidence")
        result = analyse(None, out, args.boot, dry_run=True)
    else:
        check_registration()
        if args.boot != A.BOOT_N:
            raise SystemExit("the registered analysis uses the frozen number of bootstrap draws")
        result = analyse(args.iso, args.out, args.boot, dry_run=False)
    print(json.dumps({k: v for k, v in result.items() if k != "partitions"}, indent=2))


if __name__ == "__main__":
    main()
