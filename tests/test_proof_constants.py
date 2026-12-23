"""Numerical checks of the explicit constants used in ``paper/sections/proofs.tex``.

They do not replace the proofs; they catch a wrong constant or a wrong direction.
"""

import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from dagnese_fno.geometry.closed_form import regularised_density


def _trapezoid(y, x):
    """``np.trapezoid`` exists only from NumPy 2.0; the package supports 1.22."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def test_T1_leading_constant_on_a_graded_mesh():
    """N^4 |u - I u|^2 -> |Omega|^4/120 int |u''|^2 rho^-4 for a non-uniform density."""
    x = np.linspace(-1, 1, 400_001)
    rho = 1 + 0.6 * np.sin(math.pi * x)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(x))])

    def u(t):
        return np.sin(3 * t) + t**3

    limit = 2**4 / 120 * _trapezoid((-9 * np.sin(3 * x) + 6 * x) ** 2 * rho**-4, x)
    gaps = []
    for n in (32, 128, 512):
        nodes = np.interp(np.linspace(0, cdf[-1], n + 1), cdf, x)
        err = u(x) - np.interp(x, nodes, u(nodes))
        gaps.append(abs(n**4 * _trapezoid(err**2, x) / limit - 1))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-3


@pytest.mark.parametrize("n", [3, 4, 8, 33])
@pytest.mark.parametrize("fraction", [1.0, 0.1])
def test_T2_fourier_coefficients(n, fraction):
    """pi k b_k >= 1.69 and b_k^2/2 >= 0.144/k^2 up to K_0 = floor(2/(pi^2 nu)) >= 2n."""
    nu = fraction / (math.pi**2 * n)
    k0 = int(2 / (math.pi**2 * nu) + 1e-9)
    assert k0 >= 2 * n
    for k in {1, max(1, k0 // 2), k0}:
        value = 2 * quad(lambda x, k=k: math.cos(math.pi * k * x) / math.cosh(x / nu) ** 2 / nu,
                         0, min(1.0, 40 * nu), limit=800, epsabs=1e-12)[0]
        assert value >= 1.69
        assert (value / math.pi) ** 2 / 2 >= 0.144


def test_T2_linear_floor_sum():
    """The tail sum of the proof exceeds 1/(8n), for both parities of n."""
    for n in range(3, 400):
        tail = 2 * sum(0.144 / k**2 for k in range(math.ceil(n / 2) + 1, 2 * n + 1))
        assert tail >= 1 / (8 * n)


@pytest.mark.parametrize("nu", [1.0, 0.3, 0.03, 0.003, 0.0003])
def test_T2_curvature_envelope(nu):
    """|U''| <= 8 nu^-2 exp(-2|x|/nu), in log space: cosh overflows for thin layers."""
    y = np.linspace(0, 1, 100_001)[1:] / nu
    log_curvature = np.log(2 * np.tanh(y)) + 2 * np.log(2) - 2 * y - 2 * np.log1p(np.exp(-2 * y))
    assert (log_curvature <= np.log(8) - 2 * y + 1e-12).all()


def test_T6_node_average_lemma():
    """mean_k f(k/K) <= int f + (1/K_min) int (f')^- for every K >= K_min."""
    rng = np.random.default_rng(0)
    s = np.linspace(0, 1, 50_001)
    for _ in range(100):
        c, w, p = rng.normal(size=6), rng.uniform(0, 25, 6), rng.uniform(0, 6, 6)

        def f(t, c=c, w=w, p=p):
            return np.exp((c[:, None] * np.sin(w[:, None] * t + p[:, None])).sum(0))

        values = f(s)
        integral = _trapezoid(values, s)
        fall = _trapezoid(np.maximum(-np.gradient(values, s), 0), s)
        for k_min in (4, 16, 64):
            for k in (k_min, k_min + 1, 3 * k_min):
                assert f(np.arange(k) / k).mean() <= integral + fall / k_min + 1e-4


@pytest.mark.parametrize("beta,cap", [(0.5, 10.0), (0.8, 30.0), (0.95, 100.0)])
def test_T5_cost_of_a_wrong_monitor_and_of_the_blend(beta, cap):
    """(int |u''|^2 rho^-4)^(1/2): at most (1-beta)^-2 times the uniform value for any monitor,
    and at most beta^-2 times the optimum for the exact monitor with no active cap."""
    x = torch.linspace(-1, 1, 4001, dtype=torch.float64)
    gen = torch.Generator().manual_seed(1)
    worst = 0.0
    for _ in range(40):
        k, a, b = torch.randint(1, 30, (3,), generator=gen).double()
        curv = torch.exp(6 * torch.sin(k * x + a)) + 1e-3                # |u''|
        wrong = torch.exp(10 * torch.cos(b * x + a))                     # unrelated monitor

        def constant(rho, curv=curv):
            return float(torch.trapezoid(curv ** 2 * rho ** -4, x)) ** 0.5

        def density(m, cap):
            return regularised_density(m.expand(1, 2, -1), beta=beta, cap=cap, mode="slice")[0, 0]

        uniform = constant(torch.ones_like(x))
        worst = max(worst, constant(density(wrong, cap)) / uniform)
        best = curv ** 0.4
        best = best / (torch.trapezoid(best, x) / 2)
        assert constant(density(curv ** 0.4, None)) <= beta ** -2 * constant(best) * (1 + 1e-9)
    assert 1.0 < worst <= (1 - beta) ** -2 * (1 + 1e-9)
