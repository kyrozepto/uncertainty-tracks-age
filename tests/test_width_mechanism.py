"""W1 (F0042): the width-gradient identity and its residual cancellation on the implemented grid."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from panocnn.exp import width_mechanism as wm  # noqa: E402
from panocnn.losses.targets import bin_centers, gaussian_target  # noqa: E402


def test_the_grid_is_the_implemented_one() -> None:
    assert np.allclose(wm.GRID, bin_centers(201, 0.0, 100.0).numpy(), atol=1e-5)


def test_the_float64_target_matches_gaussian_target() -> None:
    rng = np.random.default_rng(0)
    ages = rng.uniform(0, 100, 32).astype(np.float32)
    sigmas = rng.uniform(0.5, 8.0, 32).astype(np.float32)
    impl = gaussian_target(torch.as_tensor(ages), torch.as_tensor(wm.GRID, dtype=torch.float32),
                           torch.as_tensor(sigmas)).numpy()
    assert np.abs(impl - wm.target64(ages, sigmas)).max() < 1e-5


@pytest.mark.parametrize("age,sigma", [(40.0, 2.0), (4.0, 5.0), (97.0, 0.7), (60.0, 7.5)])
def test_the_closed_form_gradient_matches_autograd(age: float, sigma: float) -> None:
    rng = np.random.default_rng(1)
    logits = np.cumsum(rng.normal(0, 0.3, len(wm.GRID)))
    p = np.exp(logits - logits.max())
    p /= p.sum()
    c = torch.as_tensor(wm.GRID, dtype=torch.float64)
    s = torch.tensor(sigma, dtype=torch.float64, requires_grad=True)
    q = torch.exp(-((c - age) ** 2) / (2 * s**2))
    q = q / q.sum()
    kl = (q * (torch.log(q.clamp_min(1e-300)) - torch.log(torch.as_tensor(p)))).sum()
    (g,) = torch.autograd.grad(kl, s)
    assert math.isclose(float(g), float(wm.width_gradient(p, age, sigma)), rel_tol=1e-8, abs_tol=1e-12)


def test_the_residual_cancels_for_a_gaussian_p_in_the_interior() -> None:
    star = [wm.sigma_star(wm.gaussian_p(40.0 - r, 3.0), 40.0, step=0.01) for r in (-8, -3, 0, 3, 8)]
    assert max(star) - min(star) < 0.011
    assert abs(star[2] - 3.0) < 0.011


def test_the_residual_enters_at_the_grid_edge() -> None:
    near = wm.sigma_star(wm.gaussian_p(4.0, 3.0), 4.0, step=0.01)
    shifted = wm.sigma_star(wm.gaussian_p(10.0, 3.0), 4.0, step=0.01)
    assert abs(near - shifted) > 0.1


def test_the_fixed_point_returns_the_prior_without_variance_and_grows_with_it() -> None:
    values = [wm.fixed_point(30.0, sd**2, step=0.05) for sd in (0.0, 1.0, 2.0)]
    assert abs(values[0] - wm.SIGMA_PRIOR) < 0.051
    assert values[0] < values[1] < values[2]


def test_the_skew_p_has_the_requested_mean() -> None:
    p = wm.skew_p(40.0, 4.0, 4.0)
    assert abs(float(p @ wm.GRID) - 40.0) < 0.01
