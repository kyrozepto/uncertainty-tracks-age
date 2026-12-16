"""Notebook 23d -- residual diagnostic for the quadratic age trend h (exploratory, TMI revision).

For each head, z = standardised (ln u - h(a_hat)) with h a tune-fitted quadratic, as in the audit.
Reports the test-set R^2 of z on a restricted cubic spline of a_hat (knots at tune quantiles
5/27.5/50/72.5/95%), i.e. how much age structure the quadratic leaves in z.

    PYTHONPATH=. python notebooks23/04_z_diagnostic.py
"""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("rev", ROOT / "analysis" / "revision_checks.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def z_r2(tune, test, feature, h="quadratic"):
    """h = 'quadratic' (the audit) or 'spline' (restricted cubic, knots 5/35/65/95%, as the sensitivity)."""
    if h == "quadratic":
        q = lambda x: np.column_stack((np.ones_like(x), x / 30.0, (x / 30.0) ** 2))
    else:
        hk = np.quantile(tune["a_hat"], (0.05, 0.35, 0.65, 0.95))
        q = lambda x: R.SENS.spline_basis(x, hk)
    lu_t = np.log(np.maximum(tune[feature], 1e-6))
    coef = np.linalg.lstsq(q(tune["a_hat"]), lu_t, rcond=None)[0]
    res_t = lu_t - q(tune["a_hat"]) @ coef
    lu = np.log(np.maximum(test[feature], 1e-6))
    z = (lu - q(test["a_hat"]) @ coef - res_t.mean()) / res_t.std()
    knots = np.quantile(tune["a_hat"], (0.05, 0.275, 0.5, 0.725, 0.95))
    B = R.SENS.spline_basis(test["a_hat"], knots)
    fit = B @ np.linalg.lstsq(B, z, rcond=None)[0]
    return 1 - np.sum((z - fit) ** 2) / np.sum((z - z.mean()) ** 2)


rows = []
for head in R.HEADS:
    for pop in ("internal", "external_E0"):
        tr = R.iso_triples(head, pop)
        rows.append({"task": "Dental", "head": head, "population": pop,
                     "r2_z_on_spline": float(np.mean([z_r2(t, e, "s") for t, _, e in tr])),
                     "r2_z_on_spline_spline_h": float(np.mean([z_r2(t, e, "s", "spline") for t, _, e in tr]))})
for head, feat in R.BRAIN_HEADS.items():
    for pop in ("internal", "external_E0"):
        tr = R.brain_triples(head, pop)
        rows.append({"task": "OpenBHB", "head": head, "population": pop,
                     "r2_z_on_spline": float(np.mean([z_r2(t, e, feat) for t, _, e in tr])),
                     "r2_z_on_spline_spline_h": float(np.mean([z_r2(t, e, feat, "spline") for t, _, e in tr]))})
out = R.WS / "result" / "nb23" / "revision" / "z_diagnostic.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["task"], r["head"], r["population"], f"{r['r2_z_on_spline']:.3f}", f"{r['r2_z_on_spline_spline_h']:.3f}")
