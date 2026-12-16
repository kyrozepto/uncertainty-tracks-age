"""Notebook 23c -- post hoc CPU analyses for the TMI revision (exploratory, not registered).

Every interval below uses the frozen interval code of ``panocnn/d2/analysis.py`` (F0048 Amendment 1)
or the published sensitivity / rotation code, applied to predictions that already exist:

  iso_*        dental isolated refits (F0091): slope beta, oracle (coverage-matched) Delta W with
               95% CIs, the secondary sigma feature of the adaptive head, restricted cubic splines for
               g and h, and five-fold rotation of calibration through the 781 unseen images
  mondrian_*   group-conditional (Mondrian) split conformal with predicted-age quartile bins, against
               the age scale, for the isolated dental heads and the three F0048 brain heads
  threshold    18-year classification of internal dental test images by age-scale and
               age + uncertainty intervals (isolated refits)
  sigma_bound  share of adaptive-width sigma at the 5-year bound (main fits and refits)

None of these analyses was prespecified; the manuscript labels them as exploratory.

    PYTHONPATH=. python analysis/revision_checks.py --out result/nb23/revision
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT
PLAN = ROOT / "analysis"
sys.path.insert(0, str(ROOT))
from panocnn.d2 import analysis as A  # noqa: E402


def _load(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ISO = _load("f0091_runner", ROOT / "experiments" / "dental_isolated_calibration" / "02_isolated_calibration_analysis.py")
BRAIN = _load("f0048_runner", ROOT / "experiments" / "brain_mri" / "03_d2_analysis.py")
SENS = _load("sensitivity", PLAN / "sensitivity.py")

ISO_PREDS = WS / "result" / "nb22" / "f0091" / "f0091" / "preds"
BRAIN_RUNS = ROOT / "result" / "nb18" / "d2_core"
SEEDS = (42, 1337, 2718)
HEADS = ISO.HEADS
LEVEL_DENTAL = 1 - 0.05 / len(HEADS)
LEVEL_BRAIN = 1 - 0.05 / 3
BRAIN_HEADS = {"dldl": "spread", "adaptive": "spread", "laplace": "scale"}
ALPHA = 0.10


def iso_triples(head: str, pop: str) -> list[tuple[dict, dict, dict]]:
    out = []
    for seed in SEEDS:
        run = ISO.iso_run(ISO_PREDS, head, seed)
        cal, test = ISO.populations(run)[pop]
        out.append((run["tune"], cal, test))
    return out


def brain_triples(head: str, pop: str) -> list[tuple[dict, dict, dict]]:
    out = []
    for seed in SEEDS:
        run_dir = BRAIN_RUNS / f"D2_{head}_s{seed}"
        run = {r: A.read_role(run_dir, r) for r in A.ROLES}
        cal, test = BRAIN.populations(run)[pop]
        out.append((run["tune"], cal, test))
    return out


# ----------------------------------------------------------------------------- isolated dental
def iso_core(job: tuple[str, str]) -> list[dict]:
    head, feature = job
    rows = []
    level = LEVEL_DENTAL
    for pop in ("internal", "external_E0"):
        tr = iso_triples(head, pop)
        betas = [A.fit_scales(t, feature).beta for t, _, _ in tr]
        halves = {k: [] for k in ("age_only", "age+u")}
        covers = {k: [] for k in ("age_only", "age+u")}
        for t, c, e in tr:
            for k, iv in A.intervals(A.fit_scales(t, feature), c, e, ALPHA).items():
                if k in halves:
                    halves[k].append(iv["half"])
                    covers[k].append(iv["cover"])
        base = np.mean(halves["age_only"], axis=0)
        w = np.mean(halves["age+u"], axis=0)
        ci = A.pipeline_bootstrap_ci(tr, feature, ALPHA, "age+u", level)
        orc = A.oracle_delta(tr, feature, ALPHA, "age+u")
        mech = [A.mechanism(e, feature) for _, _, e in tr]
        mae = [float(np.mean(np.abs(e["a_hat"] - e["a"]))) for _, _, e in tr]
        rows.append({
            "head": head, "feature": feature, "population": pop, "n": len(tr[0][2]["a"]),
            "mae_mean": float(np.mean(mae)), "mae_sd": float(np.std(mae, ddof=1)),
            "r2": float(np.mean([m["r2_logu_on_ahat_quadratic"] for m in mech])),
            "rho": float(np.mean([m["rho_err_u"] for m in mech])),
            "partial_rho": float(np.mean([m["partial_rho_err_u_given_ahat"] for m in mech])),
            "beta_mean": float(np.mean(betas)), "beta_seeds": ";".join(f"{b:.3f}" for b in betas),
            "width_age_only": float(2 * base.mean()), "width_age_u": float(2 * w.mean()),
            "delta_w_pct": float(100 * (w.mean() - base.mean()) / base.mean()),
            "ci_low": ci[0], "ci_high": ci[1], "ci_level": level,
            "oracle_delta_pct": orc[0], "oracle_ci_low": orc[1], "oracle_ci_high": orc[2],
            "coverage_age_only": float(np.mean(covers["age_only"])),
            "coverage_age_u": float(np.mean(covers["age+u"])),
            "reading": A.classify(ci, A.coverage_guard(float(np.mean(covers["age+u"])), ALPHA)),
        })
    return rows


def iso_spline(head: str) -> list[dict]:
    tr = iso_triples(head, "internal")
    comparison, _ = SENS.summaries(tr, "s", {"task": "Dental", "head": head, "population": "internal"},
                                   2000, LEVEL_DENTAL)
    return [r for r in comparison if abs(r["nominal"] - 0.9) < 1e-9]


def iso_rotation(head: str) -> dict:
    """Five-fold rotation of calibration through the 781 isolated calibration + test images."""
    sys.path.insert(0, str(PLAN))
    R = _load("rotation", PLAN / "rotation.py")
    roles = [(t, c, e) for t, c, e in iso_triples(head, "internal")]
    data = R.arrays(roles, "s")
    n = len(roles[0][0]["a"])
    m = data[0].shape[1] - n
    rng = np.random.default_rng(8801)
    groups = [np.arange(len(roles[0][1]["a"])), np.arange(len(roles[0][1]["a"]), m)]
    blocks = [np.array_split(rng.permutation(g), 5) for g in groups]
    folds = [np.concatenate(x) for x in zip(*blocks)]
    d, c = R.evaluate(data, np.arange(n)[None, :], n + np.arange(m)[None, :], folds)
    np.testing.assert_allclose([d.item(), c.item()], R.reference(roles, "s", n, folds), atol=1e-7)
    draws = []
    for _ in range(125):
        t = rng.integers(n, size=(32, n))
        pool = np.empty((32, m), int)
        for block in blocks:
            for j in block:
                pool[:, j] = n + rng.choice(j, size=(32, len(j)))
        draws.extend(R.evaluate(data, t, pool, folds)[0])
    lo, hi = np.quantile(draws, [(1 - LEVEL_DENTAL) / 2, (1 + LEVEL_DENTAL) / 2])
    decision = "excluded" if lo > -5 else "established" if hi <= -5 and c.item() >= .875 else "unresolved"
    return {"head": head, "tune": n, "pool": m, "delta": d.item(), "coverage": c.item(), "lo": lo, "hi": hi,
            "level": LEVEL_DENTAL, "decision": decision}


# ----------------------------------------------------------------------------- Mondrian
def mondrian(tune: dict, cal: dict, test: dict, alpha: float, n_bins: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal of |e| within predicted-age bins fixed on the tune set (finite-sample per bin)."""
    edges = np.quantile(tune["a_hat"], np.linspace(0, 1, n_bins + 1)[1:-1])
    bc, bt = np.digitize(cal["a_hat"], edges), np.digitize(test["a_hat"], edges)
    err_c, err_t = np.abs(cal["a"] - cal["a_hat"]), np.abs(test["a"] - test["a_hat"])
    half = np.empty(len(err_t))
    for b in range(n_bins):
        s = np.sort(err_c[bc == b])
        k = math.ceil((len(s) + 1) * (1 - alpha))
        half[bt == b] = s[k - 1] if k <= len(s) else np.inf
    return half, err_t <= half


def mondrian_rows(task: str, head: str, feature: str, triples_by_pop: dict) -> list[dict]:
    rows = []
    for pop, tr in triples_by_pop.items():
        wm, cm, wa, ca, band_cov = [], [], [], [], {"mondrian": [], "age_only": []}
        ages = tr[0][2]["a"]
        for t, c, e in tr:
            h, cov = mondrian(t, c, e, ALPHA)
            iv = A.intervals(A.fit_scales(t, feature), c, e, ALPHA)["age_only"]
            wm.append(h)
            cm.append(cov)
            wa.append(iv["half"])
            ca.append(iv["cover"])
        hm, ha = np.mean(wm, axis=0), np.mean(wa, axis=0)
        covm, cova = np.mean(cm, axis=0), np.mean(ca, axis=0)
        bands = A.band_of(ages)
        per_band = {}
        for _, _, tag in A.AGE_BANDS:
            keep = bands == tag
            if keep.sum() >= A.MIN_BAND_N:
                per_band[tag] = (float(covm[keep].mean()), float(cova[keep].mean()))
        rows.append({
            "task": task, "head": head, "population": pop, "n": len(ages),
            "width_mondrian": float(2 * hm.mean()), "width_age_only": float(2 * ha.mean()),
            "delta_w_pct_vs_age": float(100 * (hm.mean() / ha.mean() - 1)),
            "coverage_mondrian": float(covm.mean()), "coverage_age_only": float(cova.mean()),
            "band_min_mondrian": min(v[0] for v in per_band.values()),
            "band_max_mondrian": max(v[0] for v in per_band.values()),
            "band_min_age": min(v[1] for v in per_band.values()),
            "band_max_age": max(v[1] for v in per_band.values()),
            "bands": json.dumps(per_band),
        })
    return rows


# ----------------------------------------------------------------------------- 18-year threshold
def threshold_rows() -> list[dict]:
    rows = []
    for head in HEADS:
        tr = iso_triples(head, "internal")
        stats = {k: [] for k in ("age_only", "age+u")}
        for t, c, e in tr:
            iv = A.intervals(A.fit_scales(t, "s"), c, e, ALPHA)
            for k in stats:
                lo, hi = e["a_hat"] - iv[k]["half"], e["a_hat"] + iv[k]["half"]
                minor = e["a"] < 18
                near = (e["a"] >= 14) & (e["a"] < 22)
                stats[k].append({
                    "n_minor": int(minor.sum()), "n_adult": int((~minor).sum()), "n_14_22": int(near.sum()),
                    "minor_called_adult": float(np.mean(lo[minor] >= 18)),
                    "adult_called_minor": float(np.mean(hi[~minor] < 18)),
                    "indeterminate_14_22": float(np.mean((lo[near] < 18) & (hi[near] >= 18))),
                    "point_minor_called_adult": float(np.mean(e["a_hat"][minor] >= 18)),
                    "point_adult_called_minor": float(np.mean(e["a_hat"][~minor] < 18)),
                    "mean_width_14_22": float(2 * iv[k]["half"][near].mean()),
                })
        for k, seeds in stats.items():
            rows.append({"head": head, "scale": k,
                         **{f: float(np.mean([s[f] for s in seeds])) for f in seeds[0]}})
    return rows


def sigma_bound_rows() -> list[dict]:
    rows = []
    sources = {"main": [(WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds" / "M3_dldl_adaptive_test.npz", 42)]
               + [(WS / "result" / "nb19" / "s1" / "s1" / "preds" / f"M3_dldl_adaptive_s{s}_test.npz", s)
                  for s in (1337, 2718)],
               "isolated": [(ISO_PREDS / f"ISO_M3_s{s}_test.npz", s) for s in SEEDS]}
    for arm, files in sources.items():
        for path, seed in files:
            sigma = np.load(path)["sigma"]
            rows.append({"arm": arm, "seed": seed, "n": len(sigma), "median": float(np.median(sigma)),
                         "at_upper_bound": float(np.mean(sigma >= 4.95)),
                         "at_lower_bound": float(np.mean(sigma <= 0.55))})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=WS / "result" / "nb23" / "revision")
    ap.add_argument("--only", default="sigma,threshold,mondrian,core,rotation,spline")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = args.only.split(",")
    if "sigma" in todo:
        write(args.out / "sigma_bound.csv", sigma_bound_rows())
        print("sigma done", flush=True)
    if "threshold" in todo:
        write(args.out / "threshold18.csv", threshold_rows())
        print("threshold done", flush=True)
    if "mondrian" in todo:
        rows = []
        for head in HEADS:
            rows += mondrian_rows("Dental", head, "s", {p: iso_triples(head, p) for p in ("internal", "external_E0")})
        for head, feat in BRAIN_HEADS.items():
            rows += mondrian_rows("OpenBHB", head, feat, {p: brain_triples(head, p) for p in ("internal", "external_E0")})
        write(args.out / "mondrian.csv", rows)
        print("mondrian done", flush=True)
    with ProcessPoolExecutor(4) as pool:
        if "core" in todo:
            jobs = [(h, "s") for h in HEADS] + [("M3", "sigma")]
            rows = [r for part in pool.map(iso_core, jobs) for r in part]
            write(args.out / "iso_core.csv", rows)
            print("core done", flush=True)
        if "rotation" in todo:
            write(args.out / "iso_rotation.csv", list(pool.map(iso_rotation, HEADS)))
            print("rotation done", flush=True)
        if "spline" in todo:
            write(args.out / "iso_spline.csv", [r for part in pool.map(iso_spline, HEADS) for r in part])
            print("spline done", flush=True)


if __name__ == "__main__":
    main()
