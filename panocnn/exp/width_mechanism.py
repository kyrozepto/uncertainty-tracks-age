"""W1 (F0042): why the adaptive DLDL width reads as an age proxy.

Theory checks on the implemented target and a synthetic simulation with a known generator.
CPU only. Nothing here reads an image or trains on the cohort. The runner is
``experiments/width_simulation/01_width_mechanism.py``.

The implemented objective (``DldlJointLoss``, ``model.sigma.mode = adaptive``) is::

    KL(q_sigma(a) || p) + |a - sum_k c_k p_k| + lambda (ln sigma - ln sigma0)^2

with ``q_sigma(a)`` the normalised Gaussian on the bin centres. ``sigma`` reaches the loss only
through ``q``, so for a fixed ``p`` its gradient is::

    d KL / d sigma = Cov_q(d^2, log q - log p) / sigma^3,   d_k = c_k - a.

Steps A-C below check that identity, where the residual ``a - a_hat`` enters it, and the
population fixed point of the width. Step E is the simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "GRID",
    "LAMBDA_SIGMA",
    "SIGMA_PRIOR",
    "SIGMA_RANGE",
    "SCENARIOS",
    "target64",
    "kl64",
    "width_gradient",
    "sigma_star",
    "gaussian_p",
    "skew_p",
    "fixed_point",
    "fixed_point_gaussian",
    "partial_spearman",
    "Generator",
    "conformal_delta",
]

GRID = np.linspace(0.0, 100.0, 201)  # bin_centers(201, 0, 100): the implemented 0.5-year grid
LAMBDA_SIGMA = 0.05
SIGMA_PRIOR = 2.0
SIGMA_RANGE = (0.5, 8.0)  # the unsaturated bound of A3_max8 (F0005, F0009)
SCENARIOS = ("S0", "S1", "S2", "S3")
_EPS = 1e-300


# --------------------------------------------------------------------------- steps A-C


def target64(age: np.ndarray, sigma: np.ndarray, centers: np.ndarray = GRID) -> np.ndarray:
    """``gaussian_target`` in float64, broadcasting ``age`` and ``sigma`` against the grid."""
    age = np.asarray(age, dtype=float)[..., None]
    sigma = np.asarray(sigma, dtype=float)[..., None]
    logits = -((centers - age) ** 2) / (2.0 * sigma**2)
    logits = logits - logits.max(axis=-1, keepdims=True)
    q = np.exp(logits)
    return q / q.sum(axis=-1, keepdims=True)


def kl64(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (q * (np.log(np.maximum(q, _EPS)) - np.log(np.maximum(p, _EPS)))).sum(axis=-1)


def width_gradient(p: np.ndarray, age, sigma, centers: np.ndarray = GRID) -> np.ndarray:
    """Closed-form ``d KL(q_sigma(age) || p) / d sigma``."""
    q = target64(age, sigma, centers)
    d2 = (centers - np.asarray(age, dtype=float)[..., None]) ** 2
    f = np.log(np.maximum(q, _EPS)) - np.log(np.maximum(p, _EPS))
    cov = (q * d2 * f).sum(-1) - (q * d2).sum(-1) * (q * f).sum(-1)
    return cov / np.asarray(sigma, dtype=float) ** 3


def sigma_star(p: np.ndarray, age: float, *, step: float = 0.001,
               lo: float = SIGMA_RANGE[0], hi: float = SIGMA_RANGE[1],
               centers: np.ndarray = GRID) -> float:
    """The width minimising ``KL(q_sigma(age) || p)`` alone, on a grid of ``step``."""
    sigmas = np.arange(lo, hi + step / 2, step)
    values = kl64(target64(np.full_like(sigmas, age), sigmas, centers), p[None, :])
    return float(sigmas[int(np.argmin(values))])


def gaussian_p(mean: float, spread: float, centers: np.ndarray = GRID) -> np.ndarray:
    return target64(mean, spread, centers)


def skew_p(mean: float, scale: float, shape: float, centers: np.ndarray = GRID) -> np.ndarray:
    """Discretised skew-normal density with the given (continuous) mean, normalised on the grid."""
    delta = shape / math.sqrt(1.0 + shape**2)
    loc = mean - scale * delta * math.sqrt(2.0 / math.pi)
    z = (centers - loc) / scale
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(shape * z / math.sqrt(2.0)))
    w = np.exp(-0.5 * z**2) * cdf
    return w / w.sum()


def fixed_point(mean: float, variance: float, *, lam: float = LAMBDA_SIGMA,
                sigma0: float = SIGMA_PRIOR, step: float = 0.01, nodes: int = 40,
                centers: np.ndarray = GRID) -> float:
    """``argmin_sigma E_A KL(q_sigma(A) || E[q_sigma(A)]) + lam (ln sigma - ln sigma0)^2``.

    ``A ~ N(mean, variance)`` by Gauss-Hermite quadrature, ages clipped to the grid. ``p`` is
    the population optimum for each ``sigma``, so this is the width the objective selects when
    the head is unrestricted.
    """
    if variance <= 0.0:
        ages, weights = np.array([mean]), np.array([1.0])
    else:
        x, w = np.polynomial.hermite_e.hermegauss(nodes)
        ages = np.clip(mean + math.sqrt(variance) * x, centers[0], centers[-1])
        weights = w / w.sum()
    sigmas = np.arange(SIGMA_RANGE[0], SIGMA_RANGE[1] + step / 2, step)
    q = target64(ages[None, :], sigmas[:, None], centers)  # (S, N, K)
    p = (weights[None, :, None] * q).sum(axis=1)  # (S, K)
    risk = (weights[None, :] * kl64(q, p[:, None, :])).sum(axis=1)
    total = risk + lam * (np.log(sigmas) - math.log(sigma0)) ** 2
    return float(sigmas[int(np.argmin(total))])


def fixed_point_gaussian(variance: float, *, lam: float = LAMBDA_SIGMA,
                         sigma0: float = SIGMA_PRIOR, step: float = 0.01) -> float:
    """The same minimiser under ``J ~ 0.5 ln(1 + V / sigma^2) + lam (ln sigma - ln sigma0)^2``."""
    sigmas = np.arange(SIGMA_RANGE[0], SIGMA_RANGE[1] + step / 2, step)
    total = 0.5 * np.log1p(variance / sigmas**2) + lam * (np.log(sigmas) - math.log(sigma0)) ** 2
    return float(sigmas[int(np.argmin(total))])


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Pearson correlation of rank residuals after a linear fit on the control's rank."""
    from scipy.stats import rankdata

    rx, ry, rc = (rankdata(v) for v in (x, y, control))
    design = np.column_stack([np.ones_like(rc), rc])

    def residual(v):
        beta, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ beta

    return float(np.corrcoef(residual(rx), residual(ry))[0, 1])


# --------------------------------------------------------------------------- step E


@dataclass
class Draw:
    x: np.ndarray        # model input, (n, 18)
    age: np.ndarray      # (n,)
    oracle_sd: np.ndarray   # posterior SD from what the input reveals
    oracle_seen_sd: np.ndarray  # posterior SD with u seen; equals oracle_sd except in S3


class Generator:
    """The registered reading ``b = A + tau eps`` with the empirical age prior.

    Ages are drawn from the cohort with a ``0.5`` y jitter, so the prior on the oracle's grid is
    exactly that mixture.
    """

    JITTER = 0.5
    NUISANCE = 16
    ORACLE_GRID = np.linspace(0.0, 100.0, 1001)

    def __init__(self, ages: np.ndarray) -> None:
        self.ages = np.asarray(ages, dtype=float)
        g = self.ORACLE_GRID
        dens = np.zeros_like(g)
        for chunk in np.array_split(self.ages, 20):
            dens += np.exp(-0.5 * ((g[:, None] - chunk[None, :]) / self.JITTER) ** 2).sum(1)
        self.log_prior = np.log(np.maximum(dens / dens.sum(), _EPS))
        self.gh_u, w = np.polynomial.hermite_e.hermegauss(20)
        self.gh_w = w / w.sum()

    @staticmethod
    def tau(scenario: str, age, u):
        age = np.asarray(age, dtype=float)
        if scenario == "S0":
            return np.full(np.broadcast(age, u).shape, 3.0)
        base = 1.0 + 0.08 * age
        if scenario == "S1":
            return base * np.ones_like(np.asarray(u, dtype=float))
        return base * np.exp(0.5 * np.asarray(u, dtype=float))

    def _posterior_sd(self, scenario: str, b: np.ndarray, u: np.ndarray | None) -> np.ndarray:
        g = self.ORACLE_GRID
        out = np.empty(len(b))
        for idx in np.array_split(np.arange(len(b)), max(1, len(b) // 2000)):
            bb = b[idx][:, None]
            if u is None:  # marginalise u by quadrature
                lik = np.zeros((len(idx), len(g)))
                for node, weight in zip(self.gh_u, self.gh_w):
                    t = self.tau(scenario, g[None, :], node)
                    lik += weight * np.exp(-0.5 * ((bb - g[None, :]) / t) ** 2) / t
                loglik = np.log(np.maximum(lik, _EPS))
            else:
                t = self.tau(scenario, g[None, :], u[idx][:, None])
                loglik = -0.5 * ((bb - g[None, :]) / t) ** 2 - np.log(t)
            logpost = loglik + self.log_prior[None, :]
            logpost -= logpost.max(axis=1, keepdims=True)
            post = np.exp(logpost)
            post /= post.sum(axis=1, keepdims=True)
            mean = post @ g
            out[idx] = np.sqrt(np.maximum(post @ g**2 - mean**2, 0.0))
        return out

    def draw(self, scenario: str, n: int, rng: np.random.Generator) -> Draw:
        age = rng.choice(self.ages, size=n) + rng.normal(0.0, self.JITTER, size=n)
        age = np.clip(age, 0.0, 100.0)
        u = rng.normal(size=n)
        b = age + self.tau(scenario, age, u) * rng.normal(size=n)
        shown = rng.normal(size=n) if scenario == "S3" else u
        x = np.column_stack([b / 50.0, shown, rng.normal(size=(n, self.NUISANCE))])
        seen = self._posterior_sd(scenario, b, u if scenario in ("S2", "S3") else None) \
            if scenario in ("S2", "S3") else None
        if scenario == "S3":
            feasible = self._posterior_sd(scenario, b, None)
        elif scenario == "S2":
            feasible = seen
        else:  # tau does not depend on u, so the u-free likelihood is exact
            feasible = self._posterior_sd(scenario, b, np.zeros(n))
            seen = feasible
        return Draw(x=x.astype(np.float32), age=age, oracle_sd=feasible, oracle_seen_sd=seen)


def conformal_delta(pred: np.ndarray, age: np.ndarray, extra: np.ndarray | None,
                    parts: tuple[np.ndarray, np.ndarray, np.ndarray], *,
                    alpha: float = 0.10) -> dict[str, float]:
    """Normalised split-conformal width at ``1 - alpha`` with a log-residual spline scale.

    ``parts`` are index arrays (scale fit, calibration, test). With ``extra = None`` the scale
    reads predicted age only.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import SplineTransformer

    fit, cal, test = parts
    resid = np.abs(age - pred)
    if extra is not None:  # a scale is read on the log scale, clipped to the fit part's 1-99%
        logu = np.log(np.maximum(np.asarray(extra, dtype=float), 1e-6))
        lo, hi = np.quantile(logu[fit], [0.01, 0.99])
        extra = np.clip(logu, lo, hi)
    cols = [pred] if extra is None else [pred, extra]
    feats = np.column_stack(cols)
    spline = SplineTransformer(n_knots=8, degree=3, extrapolation="constant").fit(feats[fit])
    reg = LinearRegression().fit(spline.transform(feats[fit]), np.log(resid[fit] + 0.05))
    scale = np.exp(reg.predict(spline.transform(feats)))
    score = resid[cal] / scale[cal]
    level = min(1.0, math.ceil((len(cal) + 1) * (1 - alpha)) / len(cal))
    q = float(np.quantile(score, level, method="higher"))
    width = 2.0 * q * scale[test]
    return {"width": float(width.mean()), "coverage": float((resid[test] <= q * scale[test]).mean())}
