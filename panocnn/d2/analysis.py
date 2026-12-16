"""D2 (OpenBHB) registered analysis for F0048: does head uncertainty narrow conformal intervals
beyond an age-only scale?

Roles (frozen split ``openbhb_split_seed42.csv``):

* ``tune``  -- checkpoint selection (done in training) and every scale parameter fitted here:
  the age curve ``g`` (quadratic in predicted age, floor 0.5 y) and the age-plus-uncertainty
  coefficient ``beta``.
* ``cal``   -- the split-conformal quantile ``q`` of ``|e| / b(x)``; nothing else.
* ``internal_test`` -- primary population (sites seen in training; exchangeable with ``cal``).
* ``external_test`` -- E0 (source calibration, unseen sites) and E1 (the first half of a
  seeded SHA-256 ordering recalibrates ``q`` locally; the other half is evaluated).

Scales (``b(x)``; interval ``a_hat +- q b(x)``):

* ``abs``      b = 1
* ``age_only`` b = g(a_hat)
* ``u``        b = u (the head's own uncertainty feature, when positive)
* ``age+u``    b = g(a_hat) * exp(clip(beta * z, -1.5, 1.5))   -- the tested scale, where z is
  the standardised residual of log u after a quadratic in a_hat (Amendment 1; as registered
  z was z(log u) itself, which counted age twice)

Delta_W = 100 (mean W_age+u / mean W_age_only - 1). As registered, the CI came from a patient
bootstrap of the seed-averaged per-case width difference divided by the seed-averaged mean
age-only width (``bootstrap_ci``; still reported as ``ci_test_only``). Amendment 1 (F0048,
2026-12-07, before any core outcome was read) makes ``pipeline_bootstrap_ci`` the decision CI:
it resamples tune, cal and evaluation cases jointly, so calibration noise is included. The
coverage-matched ``oracle_delta`` is added as a descriptive secondary, and z in age+u is
residualised on predicted age (see ``fit_scales``).
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata, spearmanr

ROLES = ("tune", "cal", "internal_test", "external_test")
ALPHAS = (0.10, 0.05)                     # 90% primary, 95% secondary
PRIMARY_FEATURE = {"dldl": "spread", "adaptive": "spread", "laplace": "scale"}
SECONDARY_FEATURES = {"adaptive": ("sigma",)}
MARGIN = -5.0                             # practical narrowing target, percent
COVERAGE_TOLERANCE = 0.025                # 2.5 percentage points below nominal
N_TESTED_HEADS = 3                        # Bonferroni family for the narrowing claim
BOOT_N = 4000
BOOT_SEED = 20261206
E1_SEED = 20261206
AGE_BANDS = ((0, 20, "<20"), (20, 30, "20-30"), (30, 40, "30-40"), (40, 50, "40-50"),
             (50, 60, "50-60"), (60, 200, "60+"))
MIN_BAND_N = 15


def read_role(run_dir: str | Path, role: str) -> dict[str, np.ndarray]:
    with open(Path(run_dir) / f"predictions_{role}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    tab: dict[str, np.ndarray] = {"id": np.array([r["id"] for r in rows])}
    for col in ("a", "a_hat", "spread", "sigma", "log_scale"):
        if col in rows[0]:
            tab[col] = np.array([float(r[col]) for r in rows])
    if "log_scale" in tab:
        tab["scale"] = np.exp(tab["log_scale"])
    return tab


def subset(tab: dict[str, np.ndarray], keep: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[keep] for k, v in tab.items()}


def e1_halves(ids: np.ndarray, seed: int = E1_SEED) -> np.ndarray:
    """True for the external local-calibration half (first half of a seeded SHA-256 order)."""
    keys = np.array([hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in ids])
    order = np.argsort(keys, kind="stable")
    cal = np.zeros(len(ids), bool)
    cal[order[: len(ids) // 2]] = True
    return cal


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile; +inf when n is too small for the level."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))

    def resid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - np.polyval(np.polyfit(b, a, 1), b)

    return float(np.corrcoef(resid(rx, rz), resid(ry, rz))[0, 1])


def coverage_lower(k: int, n: int, level: float = 0.975) -> float:
    """One-sided Clopper-Pearson lower bound."""
    return 0.0 if k == 0 else float(beta_dist.ppf(1 - level, k, n - k + 1))


@dataclass
class Scales:
    """Scale functions fitted on ``tune`` only."""

    co: np.ndarray
    feature: str | None = None
    mu: float = 0.0
    sd: float = 1.0
    beta: float = 0.0
    uco: np.ndarray | None = None   # Amendment 1: quadratic of log u on a_hat (tune); z is its residual

    def g(self, a_hat: np.ndarray) -> np.ndarray:
        return np.maximum(np.polyval(self.co, a_hat), 0.5)

    def names(self) -> list[str]:
        return ["abs", "age_only"] + ([] if self.feature is None else ["u", "age+u"])

    def __call__(self, name: str, t: dict[str, np.ndarray]) -> np.ndarray:
        if name == "abs":
            return np.ones(len(t["a_hat"]))
        if name == "age_only":
            return self.g(t["a_hat"])
        u = np.maximum(t[self.feature], 1e-6)
        if name == "u":
            return np.maximum(u, 1e-3)
        return self.g(t["a_hat"]) * np.exp(np.clip(self.beta * self.z(u, t["a_hat"]), -1.5, 1.5))

    def z(self, u: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
        """Standardised part of log u not explained by predicted age (Amendment 1)."""
        return (np.log(u) - np.polyval(self.uco, a_hat) - self.mu) / self.sd


def fit_scales(tune: dict[str, np.ndarray], feature: str | None) -> Scales:
    e = np.abs(tune["a_hat"] - tune["a"])
    sc = Scales(co=np.polyfit(tune["a_hat"], e, 2))
    if feature is None:
        return sc
    # Amendment 1: as registered, z = z(log u) still carried predicted age, so exp(beta z) added
    # a second age term on top of g and biased age+u towards the null when u was informative.
    # z is now the standardised residual of log u after a quadratic in a_hat (fitted on tune).
    lu = np.log(np.maximum(tune[feature], 1e-6))
    sc.feature, sc.uco = feature, np.polyfit(tune["a_hat"], lu, 2)
    res = lu - np.polyval(sc.uco, tune["a_hat"])
    sc.mu, sc.sd = float(res.mean()), float(res.std() + 1e-9)
    z = (res - sc.mu) / sc.sd
    target = np.log(np.maximum(e, 0.1) / sc.g(tune["a_hat"]))
    zc = z - z.mean()
    sc.beta = float(np.dot(zc, target - target.mean()) / max(np.dot(zc, zc), 1e-12))
    return sc


def intervals(sc: Scales, cal: dict[str, np.ndarray], test: dict[str, np.ndarray],
              alpha: float) -> dict[str, dict[str, np.ndarray]]:
    """Half-widths and coverage per scale; q from ``cal``, applied to ``test``."""
    e_cal = np.abs(cal["a_hat"] - cal["a"])
    e_test = np.abs(test["a_hat"] - test["a"])
    out = {}
    for name in sc.names():
        q = conformal_q(e_cal / sc(name, cal), alpha)
        half = q * sc(name, test)
        out[name] = {"half": half, "cover": e_test <= half, "q": np.array(q)}
    return out


def mechanism(tab: dict[str, np.ndarray], feature: str) -> dict[str, float]:
    """How much of the uncertainty feature is predicted age, and what is left for the error."""
    e = np.abs(tab["a_hat"] - tab["a"])
    lu = np.log(np.maximum(tab[feature], 1e-6))
    fitted = np.polyval(np.polyfit(tab["a_hat"], lu, 2), tab["a_hat"])
    r2 = 1 - float(np.var(lu - fitted) / max(np.var(lu), 1e-12))
    return {"rho_u_ahat": float(spearmanr(lu, tab["a_hat"]).statistic),
            "r2_logu_on_ahat_quadratic": r2,
            "rho_err_u": float(spearmanr(e, lu).statistic),
            "partial_rho_err_u_given_ahat": partial_spearman(e, lu, tab["a_hat"])}


def band_of(age: np.ndarray) -> np.ndarray:
    out = np.empty(len(age), dtype=object)
    for lo, hi, tag in AGE_BANDS:
        out[(age >= lo) & (age < hi)] = tag
    return out


def bootstrap_ci(diff: np.ndarray, level: float, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Two-sided percentile CI of the mean at ``level`` (patient resampling)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(BOOT_N, len(diff)))
    means = diff[idx].mean(axis=1)
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return float(lo), float(hi)


def _seed_mean_widths(seed_tabs: list[tuple[dict, dict, dict]], feature: str | None, alpha: float,
                      scale: str, it: np.ndarray | None = None, ic: np.ndarray | None = None,
                      ie: np.ndarray | None = None) -> tuple[float, float]:
    """Seed-averaged mean half-width of ``age_only`` and ``scale``, after optional resampling."""
    w_age = w_cmp = 0.0
    for tune, cal, test in seed_tabs:
        if it is not None:
            tune, cal, test = subset(tune, it), subset(cal, ic), subset(test, ie)
        sc = fit_scales(tune, feature)
        e_cal = np.abs(cal["a_hat"] - cal["a"])
        for name in ("age_only", scale):
            q = conformal_q(e_cal / sc(name, cal), alpha)
            w = q * float(sc(name, test).mean())
            if name == "age_only":
                w_age += w
            else:
                w_cmp += w
    return w_age / len(seed_tabs), w_cmp / len(seed_tabs)


def pipeline_bootstrap_ci(seed_tabs: list[tuple[dict, dict, dict]], feature: str, alpha: float,
                          scale: str, level: float, n_boot: int = BOOT_N,
                          seed: int = BOOT_SEED) -> tuple[float, float]:
    """Amendment 1 (F0048): CI of Delta_W that resamples tune, cal and evaluation cases jointly.

    ``seed_tabs`` holds one (tune, cal, eval) triple per training seed, rows in the same patient
    order across seeds. Every draw resamples the three roles independently (same indices for all
    seeds), refits g and beta on the tune draw, re-solves q on the cal draw, and evaluates on the
    eval draw. ``bootstrap_ci`` holds q and the scale parameters fixed, so its interval leaves out
    calibration noise. A post hoc dental check (result/nb17/tmi_cpu) showed a single 260-case cal
    set can move Delta_W by about 7 points, while that interval stayed about 1 point wide.
    """
    rng = np.random.default_rng(seed)
    nt, nc, ne = (len(seed_tabs[0][k]["a"]) for k in range(3))
    for tune, cal, test in seed_tabs:
        assert len(tune["a"]) == nt and len(cal["a"]) == nc and len(test["a"]) == ne
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        w_age, w_cmp = _seed_mean_widths(seed_tabs, feature, alpha, scale, rng.integers(0, nt, nt),
                                         rng.integers(0, nc, nc), rng.integers(0, ne, ne))
        deltas[b] = 100 * (w_cmp / w_age - 1)
    deltas = deltas[np.isfinite(deltas)]
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(deltas, [tail, 100 - tail])
    return float(lo), float(hi)


def oracle_delta(seed_tabs: list[tuple[dict, dict, dict]], feature: str, alpha: float,
                 scale: str = "age+u", n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                 level: float = 0.95) -> tuple[float, float, float]:
    """Amendment 1 (secondary, descriptive): coverage-matched width change on the eval set.

    For each scale, q is set on the eval set itself so that coverage is exactly nominal. This
    removes calibration noise and leaves only how well the scale orders the errors. Scales come
    from the full tune role. The bootstrap resamples eval cases and re-solves q in every draw.
    Returns (point, lo, hi) in percent.
    """

    def oracle_half(e: np.ndarray, bx: np.ndarray) -> float:
        k = math.ceil((1 - alpha) * len(e))
        return float(np.sort(e / bx)[k - 1] * bx.mean())

    parts = []
    for tune, _, test in seed_tabs:
        sc = fit_scales(tune, feature)
        parts.append((np.abs(test["a_hat"] - test["a"]), sc("age_only", test), sc(scale, test)))

    def delta(idx: np.ndarray | None) -> float:
        wa = wc = 0.0
        for e, ba, bc in parts:
            if idx is not None:
                e, ba, bc = e[idx], ba[idx], bc[idx]
            wa += oracle_half(e, ba)
            wc += oracle_half(e, bc)
        return 100 * (wc / wa - 1)

    rng = np.random.default_rng(seed)
    ne = len(parts[0][0])
    draws = np.array([delta(rng.integers(0, ne, ne)) for _ in range(n_boot)])
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(draws, [tail, 100 - tail])
    return delta(None), float(lo), float(hi)


def coverage_guard(coverage: float, alpha: float) -> bool:
    """Point coverage (seed mean) no more than COVERAGE_TOLERANCE below nominal.

    A one-sided Clopper-Pearson bound is reported but not used as the guard: with n = 362 it
    sits about 3.5 points below an exactly nominal 0.90, so a bound-based guard would make
    ``useful_narrowing`` unreachable whatever the scale did.
    """
    return coverage >= (1 - alpha) - COVERAGE_TOLERANCE


def classify(delta_ci: tuple[float, float], coverage_ok: bool) -> str:
    """Registered reading of one head (F0048)."""
    lo, hi = delta_ci
    if hi <= MARGIN and coverage_ok:
        return "useful_narrowing"
    if lo > MARGIN:
        return "no_useful_narrowing"
    return "inconclusive"


def d2_reading(head_calls: dict[str, str]) -> str:
    """Paper-level D2 replication call from the internal_test 90% per-head readings."""
    if any(v == "useful_narrowing" for v in head_calls.values()):
        return "not_replicated"
    if head_calls.get("dldl") == "no_useful_narrowing":
        return "age_mimics_uncertainty_replicated"
    return "inconclusive"
