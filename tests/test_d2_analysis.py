"""F0048 Amendment 1: pipeline bootstrap CI and oracle width (numpy only, no torch)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from panocnn.d2 import analysis as A

ROOT = Path(__file__).resolve().parents[1]


def _tab(rng, n, informative):
    a_hat = rng.uniform(10, 80, n)
    b_age = 1 + a_hat / 20
    case = np.exp(rng.normal(0, 0.8, n))           # case-specific difficulty
    b = b_age * case if informative else b_age
    # Gaussian errors: with Laplace errors even a perfect scale narrows mean width only ~3-4%
    a = a_hat + rng.normal(0, b)
    u = b * np.exp(rng.normal(0, 0.05, n))         # informative: u tracks b; else u is pure age
    return {"id": np.array([f"p{i}" for i in range(n)]), "a": a, "a_hat": a_hat, "spread": u}


def _triples(informative, n_seeds=2, sizes=(319, 650, 362), seed=0):
    rng = np.random.default_rng(seed)
    base = [_tab(rng, n, informative) for n in sizes]
    out = []
    for s in range(n_seeds):                       # seeds share patients, small prediction jitter
        r = np.random.default_rng(100 + s)
        out.append(tuple({**t, "a_hat": t["a_hat"] + r.normal(0, 0.1, len(t["a"]))} for t in base))
    return out


def test_pipeline_ci_includes_calibration_noise():
    tr = _triples(informative=False)
    lo, hi = A.pipeline_bootstrap_ci(tr, "spread", 0.10, "age+u", 0.95, n_boot=400)
    assert lo < 0 < hi                              # u carries nothing beyond age
    # the registered test-only interval is narrower: it holds q and the scale fixed
    halves = {}
    for tune, cal, test in tr:
        iv = A.intervals(A.fit_scales(tune, "spread"), cal, test, 0.10)
        for k in ("age_only", "age+u"):
            halves.setdefault(k, []).append(iv[k]["half"])
    w0, w1 = (np.mean(halves[k], axis=0) for k in ("age_only", "age+u"))
    tlo, thi = A.bootstrap_ci(100 * (w1 - w0) / w0.mean(), 0.95, seed=1)
    assert (hi - lo) > 2 * (thi - tlo)


def test_pipeline_ci_detects_real_information():
    # ~ -16% true narrowing. At D2 sizes the honest CI is ~40 points wide (inconclusive), so the
    # positive control uses 4x the D2 roles: the signal must then read as narrowing.
    tr = _triples(informative=True, sizes=(1276, 2600, 1448))
    lo, hi = A.pipeline_bootstrap_ci(tr, "spread", 0.10, "age+u", 0.95, n_boot=300)
    assert hi < A.MARGIN
    point, olo, ohi = A.oracle_delta(tr, "spread", 0.10, n_boot=300)
    assert ohi < A.MARGIN and olo <= point <= ohi


def test_age_plus_u_not_biased_by_age_in_u():
    """Amendment 1: z is residualised on a_hat, so age+u is never worse than u when u is informative."""
    tr = _triples(informative=True, sizes=(20000, 20000, 20000), n_seeds=1)
    wa, wc = A._seed_mean_widths(tr, "spread", 0.10, "age+u")
    _, wu = A._seed_mean_widths(tr, "spread", 0.10, "u")
    assert wc <= wu * 1.01 and wc / wa - 1 < -0.10


def test_oracle_delta_null_spans_zero():
    point, lo, hi = A.oracle_delta(_triples(informative=False), "spread", 0.10, n_boot=400)
    assert lo < 0 < hi and abs(point) < 5


def test_runner_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    sizes = {"tune": 120, "cal": 120, "internal_test": 100, "external_test": 80}
    base = {r: _tab(rng, n, informative=False) for r, n in sizes.items()}
    runs = tmp_path / "runs"
    for head in ("scalar", "dldl", "adaptive", "laplace"):
        for seed in (42, 1337, 2718):
            d = runs / f"D2_{head}_s{seed}"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps({"status": "done", "best_epoch": 5}))
            for role, t in base.items():
                with open(d / f"predictions_{role}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["id", "a", "a_hat", "spread", "sigma", "log_scale"])
                    for i in range(len(t["a"])):
                        w.writerow([t["id"][i], t["a"][i], t["a_hat"][i] + 0.01 * seed % 1,
                                    t["spread"][i], t["spread"][i], np.log(t["spread"][i])])
    spec = importlib.util.spec_from_file_location("d2_analysis_runner", ROOT / "experiments" / "brain_mri" / "03_d2_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "check_registration", lambda: None)
    monkeypatch.setattr(A, "BOOT_N", 50)
    monkeypatch.setattr(A.pipeline_bootstrap_ci, "__defaults__", (50, A.BOOT_SEED))
    monkeypatch.setattr(A.oracle_delta, "__defaults__", ("age+u", 50, A.BOOT_SEED, 0.95))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--runs", str(runs), "--out", str(out)])
    mod.main()
    reading = json.loads((out / "reading.json").read_text())
    assert set(reading["head_readings_internal_90"]) == {"dldl", "adaptive", "laplace"}
    rows = list(csv.DictReader(open(out / "comparison.csv")))
    r = next(x for x in rows if x["head"] == "dldl" and x["population"] == "internal"
             and x["alpha"] == "0.1" and x["scale"] == "age+u")
    assert float(r["ci_low"]) <= float(r["ci_test_only_low"]) + 1e-9
    assert float(r["ci_high"]) >= float(r["ci_test_only_high"]) - 1e-9
    assert r["oracle_delta_pct"] != "nan"
