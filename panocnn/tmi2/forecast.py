"""Incremental error forecasting: does U tell us which measurement is wrong, beyond P?

Notation (PROPOSAL.md, section 3). ``P`` is the frozen point estimate, ``Y`` the reference,
``t`` a tolerance in the measurement's own units and ``B = 1{|Y - P| > t}`` the consequential
error. Two risk forecasts are fitted on development cases with the *same* flexible effect of P,
the same regularisation grid and the same cross-validation folds:

* ``p0(P)``        -- point estimate only (cubic B-spline in P, 10 quantile knots, logistic link);
* ``p1(P, U)``     -- as p0 plus log U and one interaction log U x P.

On each evaluation case ``G = (B - p0)^2 - (B - p1)^2``. A positive mean G means the augmented
forecast gave better probabilities to the failures that happened. For the true conditional
probabilities the population gain is ``E[(m1 - m0)^2] >= 0``; for fitted rules the gain can take
either sign, so a weak baseline can manufacture a gain and a weak augmented learner can hide one.
The controls in ``controls.py`` exist to show which.

Same-patient acquisition pairs (scan 1 = reference, scan 2 = challenged). With
``e_kj = B_j - p_kj`` the per-patient mean squared error splits exactly into

    (e_k1^2 + e_k2^2) / 2 = ((e_k1 + e_k2) / 2)^2 + [(B_2 - B_1) - (p_k2 - p_k1)]^2 / 4

The first term scores the pair's mean failure burden, the second whether the change in forecast
risk tracks the change in observed failure on this patient's two scans. A U that adds the same
patient-specific increment to both scans earns exactly zero on the second term.

Everything here is NumPy / scikit-learn on CPU; no outcome is read unless the caller passes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

TOLERANCE = 5.0               # development tolerance in years (repository's "benar = error <= 5 y")
WORKLOAD = 0.10               # development review capacity: 10% of cases
C_GRID = tuple(float(c) for c in np.logspace(-3, 3, 13))
CV_FOLDS = 5
CV_SEED = 20261211
N_KNOTS = 10                  # chosen so the pure-age proxy control earns little (controls.py)
BOOT_N = 2000
BOOT_SEED = 20261211
U_FLOOR = 1e-6


# ----------------------------------------------------------------------------------------------
# Event and summaries
# ----------------------------------------------------------------------------------------------


def exceed(y: np.ndarray, p: np.ndarray, t: float = TOLERANCE) -> np.ndarray:
    return (np.abs(np.asarray(y, float) - np.asarray(p, float)) > t).astype(int)


def brier(b: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((b - p) ** 2))


def auroc(b: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(b, p)) if 0 < b.sum() < len(b) else float("nan")


def percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]:
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(draws, [tail, 100 - tail])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------------------------
# Maximum-entropy proxy: a deterministic function of P that looks like a predictive spread
# ----------------------------------------------------------------------------------------------


def maxent_spread(mean: np.ndarray, lo: float = 0.0, hi: float = 100.0, bins: int = 201) -> np.ndarray:
    """SD of the maximum-entropy distribution on the age-bin grid constrained only to ``mean``.

    p_k proportional to exp(lam * c_k), lam solved by vectorised bisection. A deterministic
    function of P, so it carries no case-specific information: any incremental gain it earns
    over p0(P) exposes an inadequate point-only forecast, not useful uncertainty.
    """
    m = np.clip(np.asarray(mean, float), lo + 1e-3, hi - 1e-3)
    c = np.linspace(lo, hi, bins)
    x = (c - (lo + hi) / 2) / ((hi - lo) / 2)            # [-1, 1]
    target = (m - (lo + hi) / 2) / ((hi - lo) / 2)
    a, b = np.full(m.shape, -800.0), np.full(m.shape, 800.0)

    def moments(lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = lam[:, None] * x[None, :]
        s -= s.max(axis=1, keepdims=True)
        w = np.exp(s)
        w /= w.sum(axis=1, keepdims=True)
        mu = w @ x
        return mu, w

    for _ in range(80):
        mid = (a + b) / 2
        mu, _ = moments(mid)
        a = np.where(mu < target, mid, a)
        b = np.where(mu >= target, mid, b)
    mu, w = moments((a + b) / 2)
    var = w @ (x ** 2) - mu ** 2
    return np.sqrt(np.maximum(var, 0.0)) * (hi - lo) / 2


# ----------------------------------------------------------------------------------------------
# Risk forecasts
# ----------------------------------------------------------------------------------------------


@dataclass
class RiskForecast:
    """One risk forecast p(B = 1 | P, extras).

    kind      ``spline`` (prespecified main family), ``linear`` (deliberately misspecified point
              effect, for the false-gain control) or ``hgb`` (sensitive nonlinear comparator).
    extras    names of extra inputs; each enters as a standardised log (``log_`` prefix in
              ``log_extras``) or as a standardised raw value.
    interact  for spline/linear: add (first extra) x standardised P.
    C         fixed inverse regularisation; None selects it from C_GRID by CV Brier score.
    """

    kind: str = "spline"
    extras: tuple[str, ...] = ()
    log_extras: tuple[str, ...] = ()
    interact: bool = True
    C: float | None = None
    _state: dict = field(default_factory=dict, repr=False)

    # -- design ----------------------------------------------------------------------------
    def _raw(self, P: np.ndarray, X: dict[str, np.ndarray]) -> list[np.ndarray]:
        cols = []
        for name in self.extras:
            v = np.asarray(X[name], float)
            cols.append(np.log(np.maximum(v, U_FLOOR)) if name in self.log_extras else v)
        return cols

    def _design(self, P: np.ndarray, X: dict[str, np.ndarray], fit: bool) -> np.ndarray:
        P = np.asarray(P, float)
        st = self._state
        if fit:
            st["p_mu"], st["p_sd"] = float(P.mean()), float(P.std() + 1e-9)
        ps = (P - st["p_mu"]) / st["p_sd"]
        raw = self._raw(P, X)
        if fit:
            st["x_mu"] = [float(v.mean()) for v in raw]
            st["x_sd"] = [float(v.std() + 1e-9) for v in raw]
        xs = [(v - m) / s for v, m, s in zip(raw, st["x_mu"], st["x_sd"])]
        if self.kind == "hgb":
            return np.column_stack([P, *raw]) if raw else P[:, None]
        if self.kind == "spline":
            if fit:
                st["spline"] = SplineTransformer(n_knots=N_KNOTS, degree=3, knots="quantile",
                                                 extrapolation="linear", include_bias=False).fit(ps[:, None])
            base = st["spline"].transform(ps[:, None])
        else:
            base = ps[:, None]
        cols = [base, *[v[:, None] for v in xs]]
        if self.interact and xs:
            cols.append((xs[0] * ps)[:, None])
        return np.hstack(cols)

    # -- fit / predict ---------------------------------------------------------------------
    def _estimator(self, C: float):
        if self.kind == "hgb":
            return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                  min_samples_leaf=20, l2_regularization=1.0,
                                                  random_state=CV_SEED)
        return LogisticRegression(C=C, max_iter=5000)

    def fit(self, P: np.ndarray, X: dict[str, np.ndarray], B: np.ndarray,
            folds: list[tuple[np.ndarray, np.ndarray]] | None = None) -> "RiskForecast":
        B = np.asarray(B, int)
        D = self._design(P, X, fit=True)
        st = self._state
        st["constant"] = None
        if B.sum() < 3 or B.sum() > len(B) - 3:
            st["constant"] = float(np.clip(B.mean(), 1e-4, 1 - 1e-4))
            return self
        C = self.C
        if C is None and self.kind != "hgb":
            folds = folds if folds is not None else cv_folds(B)
            scores = []
            for c in C_GRID:
                loss = 0.0
                for tr, te in folds:
                    if B[tr].sum() == 0 or B[tr].sum() == len(tr):
                        p = np.full(len(te), B[tr].mean())
                    else:
                        sub = RiskForecast(self.kind, self.extras, self.log_extras, self.interact, c)
                        sub.fit(np.asarray(P)[tr], {k: np.asarray(v)[tr] for k, v in X.items()}, B[tr])
                        p = sub.predict(np.asarray(P)[te], {k: np.asarray(v)[te] for k, v in X.items()})
                    loss += float(np.sum((B[te] - p) ** 2))
                scores.append(loss)
            C = C_GRID[int(np.argmin(scores))]
            st["cv_brier"] = [s / len(B) for s in scores]
        st["C"] = C
        st["model"] = self._estimator(C if C is not None else 1.0).fit(D, B)
        return self

    def predict(self, P: np.ndarray, X: dict[str, np.ndarray]) -> np.ndarray:
        st = self._state
        if st.get("constant") is not None:
            return np.full(len(P), st["constant"])
        D = self._design(P, X, fit=False)
        return np.clip(st["model"].predict_proba(D)[:, 1], 1e-6, 1 - 1e-6)

    @property
    def chosen_C(self) -> float | None:
        return self._state.get("C")


def cv_folds(B: np.ndarray, k: int = CV_FOLDS, seed: int = CV_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    k = max(2, min(k, int(B.sum()), int(len(B) - B.sum())))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(B)), B))


# Prespecified forecast pairs: (baseline, augmented) for one candidate U.
def forecast_pair(kind: str, u: str = "u", extra: tuple[str, ...] = ()) -> tuple[RiskForecast, RiskForecast]:
    """Same kind, same grid, same folds; the augmented rule adds log U (+ interaction).

    ``extra`` names inputs present in *both* forecasts (e.g. a condition flag or an image
    quality measure) so that U is judged beyond them.
    """
    base = RiskForecast(kind, extras=extra, log_extras=(), interact=False)
    aug = RiskForecast(kind, extras=(u, *extra), log_extras=(u,), interact=(kind != "hgb"))
    return base, aug


def fit_pair(kind: str, dev: dict[str, np.ndarray], u: str, t: float,
             extra: tuple[str, ...] = (), point: str = "a_hat") -> tuple[RiskForecast, RiskForecast]:
    B = exceed(dev["a"], dev[point], t)
    folds = cv_folds(B) if B.sum() >= 3 else None
    base, aug = forecast_pair(kind, u, extra)
    base.fit(dev[point], dev, B, folds)
    aug.fit(dev[point], dev, B, folds)
    return base, aug


# ----------------------------------------------------------------------------------------------
# Location control: does U only move the centre?
# ----------------------------------------------------------------------------------------------


@dataclass
class LocationModel:
    """Ridge regression of the signed error Y - P on spline(P) + log U (+ interaction), on dev.

    Re-centring P with it and refitting both forecasts on the corrected point asks whether U
    still forecasts B once any location (bias) information it carries is used up.
    """

    u: str = "u"
    alpha: float = 1.0
    _f: RiskForecast | None = None
    _m: Ridge | None = None

    def fit(self, dev: dict[str, np.ndarray]) -> "LocationModel":
        self._f = RiskForecast("spline", extras=(self.u,), log_extras=(self.u,), interact=True)
        D = self._f._design(dev["a_hat"], dev, fit=True)
        self._m = Ridge(alpha=self.alpha).fit(D, dev["a"] - dev["a_hat"])
        return self

    def correct(self, tab: dict[str, np.ndarray]) -> np.ndarray:
        D = self._f._design(tab["a_hat"], tab, fit=False)
        return tab["a_hat"] + self._m.predict(D)


# ----------------------------------------------------------------------------------------------
# Evaluation on one population
# ----------------------------------------------------------------------------------------------


def review_caught(B: np.ndarray, score: np.ndarray, workload: float, rng: np.random.Generator) -> float:
    """Large errors caught per 100 patients when the top ``workload`` fraction is reviewed.

    Ties in the score are broken at random (a point-only forecast ties every case with equal P).
    """
    n = len(B)
    k = int(round(workload * n))
    order = np.lexsort((rng.random(n), -score))
    return 100.0 * float(B[order[:k]].sum()) / n


def gain_summary(B: np.ndarray, p0: np.ndarray, p1: np.ndarray, *, workload: float = WORKLOAD,
                 n_boot: int = BOOT_N, seed: int = BOOT_SEED, level: float = 0.95) -> dict[str, float]:
    """Fixed-rule evaluation: Brier gain and review gain with paired patient-bootstrap CIs."""
    B = np.asarray(B, int)
    G = (B - p0) ** 2 - (B - p1) ** 2
    rng = np.random.default_rng(seed)
    n = len(B)
    idx = rng.integers(0, n, size=(n_boot, n))
    g_draws = G[idx].mean(axis=1)
    tie = np.random.default_rng(seed + 1)
    r0 = review_caught(B, p0, workload, tie)
    r1 = review_caught(B, p1, workload, tie)
    r_draws = np.empty(n_boot)
    for i in range(n_boot):
        j = idx[i]
        r_draws[i] = review_caught(B[j], p1[j], workload, tie) - review_caught(B[j], p0[j], workload, tie)
    k = int(round(workload * n))
    b0 = brier(B, p0)
    out = {
        "n": n, "events": int(B.sum()), "base_rate": float(B.mean()),
        "brier_p0": b0, "brier_p1": brier(B, p1),
        "gain": float(G.mean()), "gain_rel_pct": 100 * float(G.mean()) / b0 if b0 > 0 else float("nan"),
        "auroc_p0": auroc(B, p0), "auroc_p1": auroc(B, p1),
        "mean_p0": float(p0.mean()), "mean_p1": float(p1.mean()),
        f"caught100_p0_w{workload:.2f}": r0, f"caught100_p1_w{workload:.2f}": r1,
        f"caught100_oracle_w{workload:.2f}": 100.0 * min(k, int(B.sum())) / n,
        "review_gain_per100": r1 - r0,
    }
    out["gain_lo"], out["gain_hi"] = percentile_ci(g_draws, level)
    out["review_lo"], out["review_hi"] = percentile_ci(r_draws, level)
    return out


def procedure_gain_ci(dev: dict[str, np.ndarray], ev: dict[str, np.ndarray], kind: str, u: str,
                      t: float, *, extra: tuple[str, ...] = (), n_boot: int = 500,
                      seed: int = BOOT_SEED, level: float = 0.95) -> tuple[float, float]:
    """CI of the mean Brier gain for the repeatable procedure: resample dev and eval patients,
    refit both forecasts (C held at the values chosen on the full dev set), re-evaluate."""
    base, aug = fit_pair(kind, dev, u, t, extra)
    Cs = (base.chosen_C, aug.chosen_C)
    rng = np.random.default_rng(seed)
    nd, ne = len(dev["a"]), len(ev["a"])
    draws = np.empty(n_boot)
    for i in range(n_boot):
        jd, je = rng.integers(0, nd, nd), rng.integers(0, ne, ne)
        d = {k: np.asarray(v)[jd] for k, v in dev.items()}
        e = {k: np.asarray(v)[je] for k, v in ev.items()}
        Bd = exceed(d["a"], d["a_hat"], t)
        b0, b1 = forecast_pair(kind, u, extra)
        b0.C, b1.C = Cs
        b0.fit(d["a_hat"], d, Bd)
        b1.fit(d["a_hat"], d, Bd)
        Be = exceed(e["a"], e["a_hat"], t)
        p0, p1 = b0.predict(e["a_hat"], e), b1.predict(e["a_hat"], e)
        draws[i] = float(np.mean((Be - p0) ** 2 - (Be - p1) ** 2))
    return percentile_ci(draws, level)


def evaluate(dev: dict[str, np.ndarray], ev: dict[str, np.ndarray], u: str, *, t: float = TOLERANCE,
             kinds: tuple[str, ...] = ("spline", "hgb", "linear"), extra: tuple[str, ...] = (),
             workload: float = WORKLOAD, n_boot: int = BOOT_N, procedure_boot: int = 0,
             location_control: bool = True) -> list[dict]:
    """All prespecified comparisons of one candidate U on one population."""
    rows = []
    B = exceed(ev["a"], ev["a_hat"], t)
    for kind in kinds:
        base, aug = fit_pair(kind, dev, u, t, extra)
        p0, p1 = base.predict(ev["a_hat"], ev), aug.predict(ev["a_hat"], ev)
        row = {"comparison": f"{kind}", "u": u, "extra": "+".join(extra) or "-", "t": t,
               "C_p0": base.chosen_C, "C_p1": aug.chosen_C, **gain_summary(B, p0, p1, workload=workload,
                                                                           n_boot=n_boot)}
        if procedure_boot and kind == "spline":
            row["proc_gain_lo"], row["proc_gain_hi"] = procedure_gain_ci(dev, ev, kind, u, t, extra=extra,
                                                                         n_boot=procedure_boot)
        rows.append(row)
    if location_control:
        loc = LocationModel(u).fit(dev)
        dev_c = {**dev, "a_hat": loc.correct(dev)}
        ev_c = {**ev, "a_hat": loc.correct(ev)}
        Bc = exceed(ev_c["a"], ev_c["a_hat"], t)
        base, aug = fit_pair("spline", dev_c, u, t, extra)
        p0, p1 = base.predict(ev_c["a_hat"], ev_c), aug.predict(ev_c["a_hat"], ev_c)
        rows.append({"comparison": "spline_location_corrected", "u": u, "extra": "+".join(extra) or "-",
                     "t": t, "C_p0": base.chosen_C, "C_p1": aug.chosen_C,
                     "mae_before": float(np.mean(np.abs(ev["a"] - ev["a_hat"]))),
                     "mae_after": float(np.mean(np.abs(ev_c["a"] - ev_c["a_hat"]))),
                     **gain_summary(Bc, p0, p1, workload=workload, n_boot=n_boot)})
    return rows


# ----------------------------------------------------------------------------------------------
# Acquisition pairs
# ----------------------------------------------------------------------------------------------


def pair_components(B1: np.ndarray, B2: np.ndarray, p01: np.ndarray, p02: np.ndarray,
                    p11: np.ndarray, p12: np.ndarray) -> dict[str, np.ndarray]:
    """Per-patient gains (baseline loss minus augmented loss) of the exact decomposition."""
    def parts(pa: np.ndarray, pb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e1, e2 = B1 - pa, B2 - pb
        return ((e1 + e2) / 2) ** 2, ((B2 - B1) - (pb - pa)) ** 2 / 4

    m0, w0 = parts(p01, p02)
    m1, w1 = parts(p11, p12)
    total0 = ((B1 - p01) ** 2 + (B2 - p02) ** 2) / 2
    total1 = ((B1 - p11) ** 2 + (B2 - p12) ** 2) / 2
    out = {"mean_pair": m0 - m1, "within_pair": w0 - w1, "total": total0 - total1}
    assert np.allclose(out["mean_pair"] + out["within_pair"], out["total"], atol=1e-12)
    return out


def pair_summary(B1: np.ndarray, B2: np.ndarray, p01: np.ndarray, p02: np.ndarray, p11: np.ndarray,
                 p12: np.ndarray, *, n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                 level: float = 0.95) -> dict[str, float]:
    B1, B2 = np.asarray(B1, int), np.asarray(B2, int)
    comp = pair_components(B1, B2, p01, p02, p11, p12)
    n = len(B1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict[str, float] = {
        "pairs": n, "events_scan1": int(B1.sum()), "events_scan2": int(B2.sum()),
        "discordant_up": int(((B1 == 0) & (B2 == 1)).sum()),     # failure appears on scan 2
        "discordant_down": int(((B1 == 1) & (B2 == 0)).sum()),   # failure disappears on scan 2
        "mean_dp0": float(np.mean(p02 - p01)), "mean_dp1": float(np.mean(p12 - p11)),
    }
    for name, g in comp.items():
        draws = g[idx].mean(axis=1)
        out[f"{name}_gain"] = float(g.mean())
        out[f"{name}_lo"], out[f"{name}_hi"] = percentile_ci(draws, level)
        out[f"{name}_sd"] = float(g.std(ddof=1)) if n > 1 else float("nan")
    # Does the change in augmented risk rank the direction of failure change? (descriptive)
    dB = B2 - B1
    d1 = (p12 - p11) - (p02 - p01)
    if (dB != 0).any():
        out["mean_extra_dp_when_up"] = float(d1[dB > 0].mean()) if (dB > 0).any() else float("nan")
        out["mean_extra_dp_when_down"] = float(d1[dB < 0].mean()) if (dB < 0).any() else float("nan")
    return out


def required_pairs(effect_sd: float, alpha: float = 0.05, power: float = 0.90) -> int:
    """Normal-approximation number of pairs for a one-sample mean test of within-pair gain."""
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(math.ceil((z / effect_sd) ** 2))
