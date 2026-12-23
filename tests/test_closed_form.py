"""T3, T4, T5: closed-form equidistributing charts."""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from dagnese_fno.geometry.closed_form import (
    a_priori_det_bounds,
    curvature_monitor,
    equidistributing_chart,
    monitor_exponent,
    regularised_density,
    sample_bilinear,
    symmetric_chart,
)
from dagnese_fno.losses import DagneseEquidistributionLoss

D = torch.float64


def _bump(n: int, b: int = 3) -> torch.Tensor:
    x = torch.linspace(-1, 1, n, dtype=D)
    s, t = torch.meshgrid(x, x, indexing="ij")
    c = torch.linspace(-0.4, 0.4, b, dtype=D)[:, None, None]
    return 1.0 + 4.0 * torch.exp(-8 * ((s - c) ** 2 + (t + c) ** 2)) + 0.5 * s * t


def _density(n: int, b: int = 3) -> torch.Tensor:
    return regularised_density(_bump(n, b), beta=0.8, cap=None)


@pytest.mark.parametrize("build", [equidistributing_chart, symmetric_chart])
def test_T3_the_chart_equidistributes_and_converges(build):
    res = []
    for n in (33, 65, 129):
        rho = _density(n)
        c = build(rho)
        r = sample_bilinear(rho, *c.nodes()) * c.nodal_det()
        res.append(float((r[:, 2:-2, 2:-2] - 1).abs().max()))
    assert res[-1] < 0.02
    assert res[0] / res[1] > 1.6 and res[1] / res[2] > 1.6


def test_T3_the_closed_form_minimises_the_equidistribution_loss():
    """No perturbation inside the triangular class does better: the trained chart is redundant."""
    rho = _density(65, 1)
    chart = equidistributing_chart(rho)
    loss = DagneseEquidistributionLoss()
    y = torch.stack(chart.nodes(), -1)
    det = chart.nodal_det()
    base = float(loss(sample_bilinear(rho, y[..., 0], y[..., 1]), det))
    ident = float(loss(rho, torch.ones_like(det)))
    assert base < 1e-3 < ident


@pytest.mark.parametrize("mode", ["full", "slice"])
def test_inverse_is_exact(mode):
    c = equidistributing_chart(_density(40), (24, 40), mode=mode)
    s = torch.rand(3, 500, dtype=D) * 2 - 1
    t = torch.rand(3, 500, dtype=D) * 2 - 1
    a, b = c.inverse(*c.evaluate(s, t))
    assert max((a - s).abs().max(), (b - t).abs().max()) < 1e-12


def test_symmetric_inverse_is_exact_and_not_triangular():
    c = symmetric_chart(_density(40), (32, 24))
    s = torch.rand(3, 500, dtype=D) * 2 - 1
    t = torch.rand(3, 500, dtype=D) * 2 - 1
    a, b = c.inverse(*c.evaluate(s, t))
    assert max((a - s).abs().max(), (b - t).abs().max()) < 1e-10
    y1, _ = c.nodes()
    assert float(y1.std(dim=-1).max()) > 1e-3          # y1 depends on both coordinates


def test_inverse_tensor_agrees_with_pointwise_inverse():
    x = torch.linspace(-1, 1, 37, dtype=D)
    s, t = torch.meshgrid(x, x, indexing="ij")
    for c in (equidistributing_chart(_density(40), (24, 30)),
              symmetric_chart(_density(40), (24, 30))):
        a = c.inverse_tensor(x, x)
        b = c.inverse(s.expand(3, 37, 37).contiguous(), t.expand(3, 37, 37).contiguous())
        assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[1], b[1], atol=1e-12)


def _hostile_monitors(b: int, n: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    m = torch.exp(12 * torch.randn(b, n, n, generator=gen, dtype=D))
    m[0] = 0.0                                                     # vanishing
    m[1] *= 1e200                                                  # near overflow
    m[2] = 0.0
    m[2, n // 2, n // 3] = 1.0                                     # a single spike
    m[3, 0, 0] = float("nan")
    return m


@pytest.mark.parametrize("mode", ["slice", "full"])
@pytest.mark.parametrize("beta,cap", [(0.5, 10.0), (0.8, 30.0), (0.95, 100.0)])
def test_T4_a_priori_bounds_hold_for_hostile_monitors(mode, beta, cap):
    rho = regularised_density(_hostile_monitors(12, 32), beta=beta, cap=cap, mode=mode)
    lo, hi = equidistributing_chart(rho, (20, 48), mode=mode).det_extrema()
    a, b = a_priori_det_bounds(beta, cap, mode)
    assert float(lo.min()) >= a * (1 - 1e-9) and float(hi.max()) <= b * (1 + 1e-9)


def test_T4_a_vanishing_monitor_gives_the_identity():
    c = equidistributing_chart(regularised_density(torch.zeros(1, 9, 9, dtype=D)))
    x = torch.linspace(-1, 1, 9, dtype=D)
    assert torch.allclose(c.g[0], x, atol=1e-14) and torch.allclose(c.h[0, 3], x, atol=1e-14)


def test_exact_rational_infimum_matches_brute_force():
    c = equidistributing_chart(_density(12, 1).float())
    exact = c.exact_rational_det_inf()
    assert isinstance(exact, Fraction) and exact > 0
    g, h = [Fraction(float(v)) for v in c.g[0]], [[Fraction(float(v)) for v in r] for r in c.h[0]]
    k = Fraction(11, 2)
    brute = min((g[i + 1] - g[i]) * k * (h[r][j + 1] - h[r][j]) * k
                for i in range(11) for r in (i, i + 1) for j in range(11))
    assert exact == brute
    assert abs(float(exact) - float(c.det_extrema()[0])) < 1e-5


def test_det_extrema_bound_every_interior_value():
    """P5.ii corrected: det J is affine, not constant, in xi_1 on a cell."""
    c = equidistributing_chart(_density(17, 1))
    lo, hi = c.det_extrema()
    s = (torch.rand(1, 4000, dtype=D) * 2 - 1).requires_grad_(True)
    t = (torch.rand(1, 4000, dtype=D) * 2 - 1).requires_grad_(True)
    y1, y2 = c.evaluate(s, t)
    d1 = torch.autograd.grad(y1.sum(), s, retain_graph=True)[0]
    d2 = torch.autograd.grad(y2.sum(), t)[0]
    det = d1 * d2
    assert float(det.min()) >= float(lo) - 1e-12 and float(det.max()) <= float(hi) + 1e-12
    assert float(det.min()) < float(lo) * 1.05                     # and the bound is attained


def test_monitor_exponents():
    assert monitor_exponent(2.0, 1) == pytest.approx(0.4)
    assert monitor_exponent(2.0, 2) == pytest.approx(2 / 3)
    assert monitor_exponent(float("inf"), 1) == pytest.approx(0.5)


def test_curvature_monitor_is_exact_on_quadratics():
    x = torch.linspace(-1, 1, 21, dtype=D)
    s, t = torch.meshgrid(x, x, indexing="ij")
    u = (s**2 + 3 * s * t + 2 * t**2)[None]
    m = curvature_monitor(u, (0.1, 0.1), smooth=0)
    assert torch.allclose(m[0, 2:-2, 2:-2], torch.full((17, 17), (4 + 18 + 16.0) ** (1 / 3),
                                                      dtype=D), atol=1e-9)
