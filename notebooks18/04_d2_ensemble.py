"""Notebook 18e -- F0050 registered seed-ensemble analysis on OpenBHB (local, CPU).

Builds a 3-member seed ensemble per head from the finished D2 core runs (seeds 42, 1337, 2718)
and applies the frozen interval procedure of ``panocnn/d2/analysis.py`` (F0048 after
Amendment 1, SHA-256 86586fd4...) to the ensemble as one system:

    a_hat     = mean of the three seeds' a_hat
    ens_sd    = SD (ddof=1) of the three seeds' a_hat          (epistemic, primary feature)
    aleatoric = root mean square of the seeds' own SD           (spread; laplace: sqrt(2) * b)
    total     = sqrt(aleatoric^2 + ens_sd^2)

    python notebooks18/04_d2_ensemble.py --runs result/nb18/d2_core --out result/nb18/d2_ensemble

Refuses to run unless F0050 holds both the analysis.py hash and this file's own hash.
``--dry-run`` replaces every true age with a synthetic one (a_hat plus noise drawn from the
age-only curve of the tune role), so the code path runs without reading any outcome. Its output
goes to a separate folder and is not evidence.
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

TESTED = ("dldl", "adaptive", "laplace")          # Bonferroni family, as F0048
DESCRIPTIVE = ("scalar",)                         # ens_sd only (no own spread)
SEEDS = (42, 1337, 2718)
FEATURES = ("ens_sd", "aleatoric", "total")
PRIMARY = "ens_sd"
FINDING = ROOT / "experiments" / "findings" / "F0050-d2-seed-ensemble.md"
DRY_SEED = 20261210


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_registration() -> None:
    if not FINDING.is_file():
        raise SystemExit(f"register {FINDING.name} before opening test outcomes")
    text = FINDING.read_text(encoding="utf-8")
    for path in (ROOT / "panocnn" / "d2" / "analysis.py", Path(__file__).resolve()):
        h = sha_lf(path)
        if h not in text:
            raise SystemExit(f"{path.name} sha256 {h} is not frozen in {FINDING.name}")
    if A.BOOT_N != 4000:
        raise SystemExit("registered bootstrap count is 4000")


def own_sd(head: str, tab: dict[str, np.ndarray]) -> np.ndarray | None:
    if head in ("dldl", "adaptive"):
        return tab["spread"]
    if head == "laplace":
        return np.sqrt(2.0) * tab["scale"]
    return None


def ensemble(runs: Path, head: str) -> dict[str, dict[str, np.ndarray]]:
    """role -> ensemble table, rows in seed-42 order (ids checked across seeds)."""
    out = {}
    for role in A.ROLES:
        tabs = [A.read_role(runs / f"D2_{head}_s{s}", role) for s in SEEDS]
        ref = tabs[0]["id"]
        for t in tabs[1:]:
            order = {k: i for i, k in enumerate(t["id"])}
            if set(order) != set(ref):
                raise SystemExit(f"{head}/{role}: ids differ across seeds")
            idx = np.array([order[k] for k in ref])
            for k in t:
                t[k] = t[k][idx]
        for t in tabs[1:]:
            if not np.allclose(t["a"], tabs[0]["a"]):
                raise SystemExit(f"{head}/{role}: labels differ across seeds")
        ah = np.stack([t["a_hat"] for t in tabs])
        tab = {"id": ref, "a": tabs[0]["a"], "a_hat": ah.mean(0),
               "ens_sd": np.maximum(ah.std(0, ddof=1), 1e-6)}
        sds = [own_sd(head, t) for t in tabs]
        if sds[0] is not None:
            tab["aleatoric"] = np.sqrt(np.mean(np.stack(sds) ** 2, axis=0))
            tab["total"] = np.sqrt(tab["aleatoric"] ** 2 + tab["ens_sd"] ** 2)
        out[role] = tab
    return out


def fake_outcomes(ens: dict[str, dict[str, np.ndarray]]) -> None:
    """Dry run: true ages replaced by a_hat + Laplace noise scaled by a fixed age curve."""
    rng = np.random.default_rng(DRY_SEED)
    for tab in ens.values():
        b = 1.0 + 0.05 * np.abs(tab["a_hat"] - 20)
        tab["a"] = tab["a_hat"] + rng.laplace(0.0, b)


def populations(ens: dict) -> dict[str, tuple[dict, dict]]:
    ext = ens["external_test"]
    half = A.e1_halves(ext["id"])
    return {"internal": (ens["cal"], ens["internal_test"]),
            "external_E0": (ens["cal"], ext),
            "external_E1": (A.subset(ext, half), A.subset(ext, ~half))}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "result" / "nb18" / "d2_core")
    ap.add_argument("--out", type=Path, default=ROOT / "result" / "nb18" / "d2_ensemble")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--boot", type=int, default=A.BOOT_N)
    args = ap.parse_args()
    if args.dry_run:
        args.out = args.out.with_name(args.out.name + "_DRYRUN_not_evidence")
    else:
        check_registration()
        if args.boot != 4000:
            raise SystemExit("registered bootstrap count is 4000")
    args.out.mkdir(parents=True, exist_ok=True)

    level = 1 - 0.05 / len(TESTED)
    cmp_rows, conf_rows, mech_rows, point_rows = [], [], [], []
    calls: dict[str, str] = {}

    for head in TESTED + DESCRIPTIVE:
        ens = ensemble(args.runs, head)
        if args.dry_run:
            fake_outcomes(ens)
        feats = [f for f in FEATURES if f in ens["tune"]]
        for pop, (cal, ev) in populations(ens).items():
            e = np.abs(ev["a_hat"] - ev["a"])
            point_rows.append({"head": head, "population": pop, "n": len(e),
                               "mae": float(e.mean()), "rmse": float(np.sqrt(np.mean(e ** 2)))})
            for feat in feats:
                mech_rows.append({"head": head, "population": pop, "feature": feat,
                                  **A.mechanism(ev, feat)})
                sc = A.fit_scales(ens["tune"], feat)
                for alpha in A.ALPHAS:
                    res = A.intervals(sc, cal, ev, alpha)
                    w_age = float(res["age_only"]["half"].mean())
                    for name, r in res.items():
                        conf_rows.append({"head": head, "population": pop, "feature": feat,
                                          "alpha": alpha, "scale": name,
                                          "mean_half": float(r["half"].mean()),
                                          "coverage": float(r["cover"].mean()), "beta": sc.beta})
                    for scale in ("age+u", "u"):
                        primary = (head in TESTED and pop == "internal" and alpha == 0.10
                                   and feat == PRIMARY and scale == "age+u")
                        lvl = level if primary else 0.95
                        triple = [(ens["tune"], cal, ev)]
                        ci = A.pipeline_bootstrap_ci(triple, feat, alpha, scale, lvl, args.boot)
                        orc = A.oracle_delta(triple, feat, alpha, scale, args.boot)
                        dw = 100 * (float(res[scale]["half"].mean()) / w_age - 1)
                        cov = float(res[scale]["cover"].mean())
                        row = {"head": head, "population": pop, "feature": feat, "alpha": alpha,
                               "scale": scale, "w_age_only": w_age,
                               "w_scale": float(res[scale]["half"].mean()), "delta_w_pct": dw,
                               "ci_lo": ci[0], "ci_hi": ci[1], "ci_level": lvl,
                               "oracle_pct": orc[0], "oracle_lo": orc[1], "oracle_hi": orc[2],
                               "coverage": cov, "primary": primary}
                        if primary:
                            row["reading"] = A.classify(ci, A.coverage_guard(cov, alpha))
                            calls[head] = row["reading"]
                        cmp_rows.append(row)
        print(f"{head}: done", flush=True)

    if any(v == "useful_narrowing" for v in calls.values()):
        reading = "epistemic_adds"
    elif all(v == "no_useful_narrowing" for v in calls.values()):
        reading = "age_only_sufficient"
    else:
        reading = "inconclusive"

    write_csv(args.out / "comparison.csv", cmp_rows)
    write_csv(args.out / "conformal.csv", conf_rows)
    write_csv(args.out / "mechanism.csv", mech_rows)
    write_csv(args.out / "point.csv", point_rows)
    (args.out / "reading.json").write_text(json.dumps(
        {"finding": "F0050", "dry_run": args.dry_run, "head_calls": calls, "reading": reading,
         "analysis_sha256": sha_lf(ROOT / "panocnn" / "d2" / "analysis.py"),
         "runner_sha256": sha_lf(Path(__file__).resolve()), "n_boot": args.boot,
         "bonferroni_level": level}, indent=2))
    for r in cmp_rows:
        if r["primary"]:
            print(f"{r['head']:9s} dW {r['delta_w_pct']:+.1f}% CI [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]"
                  f" cov {r['coverage']:.3f} -> {r['reading']}")
    print("F0050 reading:", reading, "(DRY RUN, not evidence)" if args.dry_run else "")


if __name__ == "__main__":
    main()
