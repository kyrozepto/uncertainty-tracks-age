"""Exploratory checks for the brain beta-NLL Laplace head (F0092), matching the other brain heads.

Not prespecified. Adds, for the laplace_beta head only:
  rotation  five-fold calibration rotation over the 1,012 brain images unseen by fitting and selection
            (rotation design of the other brain heads, level 0.95 because the head is its own family)
  splines   restricted cubic splines for g and h, internal test set, nominal 90%
  mondrian  intervals within predicted-age quartiles against the quadratic age scale

    PYTHONPATH=. python analysis/beta_extras.py
Writes result/nb23/revision/beta_extras.csv
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rev", ROOT / "analysis" / "revision_checks.py")
REV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REV)
A, SENS = REV.A, REV.SENS

HEAD, FEATURE, LEVEL = "laplace_beta", "scale", 0.95
REV.BRAIN_RUNS = ROOT / "result" / "nb23" / "d2_beta" / "d2_core"


def rotation() -> dict:
    sys.path.insert(0, str(REV.PLAN))
    R = REV._load("rotation", REV.PLAN / "rotation.py")
    seeds = []
    for seed in REV.SEEDS:
        run_dir = REV.BRAIN_RUNS / f"D2_{HEAD}_s{seed}"
        run = {r: A.read_role(run_dir, r) for r in A.ROLES}
        seeds.append((run["tune"], REV.BRAIN.populations(run)))
    row = R.audit(("MRI", "Laplace beta-NLL", FEATURE, LEVEL, seeds))
    return {"check": "rotation", "delta_w_pct": row["delta"], "ci_low": row["lo"], "ci_high": row["hi"],
            "coverage": row["coverage"], "level": LEVEL, "note": row["decision"]}


def splines() -> dict:
    tr = REV.brain_triples(HEAD, "internal")
    comparison, _ = SENS.summaries(tr, FEATURE, {"task": "OpenBHB", "head": HEAD, "population": "internal"},
                                   2000, LEVEL)
    r = [x for x in comparison if abs(x["nominal"] - 0.9) < 1e-9 and x["variant"] == "spline_both"][0]
    return {"check": "spline_both", "delta_w_pct": r["delta_w_pct"], "ci_low": r["ci_low"],
            "ci_high": r["ci_high"], "coverage": r.get("coverage_age_u", ""), "level": LEVEL, "note": ""}


def mondrian() -> list[dict]:
    rows = REV.mondrian_rows("OpenBHB", HEAD, FEATURE,
                             {p: REV.brain_triples(HEAD, p) for p in ("internal", "external_E0")})
    return [{"check": f"mondrian_{r['population']}", "delta_w_pct": r["delta_w_pct_vs_age"], "ci_low": "",
             "ci_high": "", "coverage": r["coverage_mondrian"], "level": "",
             "note": f"age-only coverage {r['coverage_age_only']:.3f}"} for r in rows]


def main() -> None:
    rows = [rotation(), splines(), *mondrian()]
    out = REV.WS / "result" / "nb23" / "revision" / "beta_extras.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
