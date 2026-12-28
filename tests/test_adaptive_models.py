"""Adaptive Chart Operator, Geo-FNO baseline, fast spectral layer, and their data."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dagnese_fno.data import burgers_dataset, screened_dataset, solve_screened
from dagnese_fno.geometry.closed_form import a_priori_det_bounds
from dagnese_fno.models import (
    AdaptiveChartOperator,
    GeoFNO2d,
    SpectralConv2d,
    TruncatedSpectralConv2d,
)


@pytest.mark.parametrize("shape", [(24, 40), (17, 33), (20, 64)])
def test_truncated_dft_equals_the_fft_layer(shape):
    torch.manual_seed(0)
    a = SpectralConv2d(3, 5, 6, 8, init="normal")
    b = TruncatedSpectralConv2d(3, 5, 6, 8)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 3, *shape, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 5, *shape, dtype=torch.float64)
    ga = torch.autograd.grad((a(x) * y).sum(), x)[0]
    gb = torch.autograd.grad((b(x) * y).sum(), x)[0]
    assert torch.allclose(a(x), b(x), atol=1e-6) and torch.allclose(ga, gb, atol=1e-5)


def test_truncated_dft_refuses_overlapping_modes():
    with pytest.raises(ValueError):
        TruncatedSpectralConv2d(1, 1, 6, 4)(torch.zeros(1, 1, 8, 16))


def _model(**kw) -> AdaptiveChartOperator:
    torch.manual_seed(0)
    base = {"in_fields": 1, "grid": (8, 24), "width": 6, "modes": (3, 6), "n_layers": 2}
    return AdaptiveChartOperator(**{**base, **kw})


def test_arms_share_parameters_and_differ_only_in_the_mesh():
    x = torch.randn(2, 1, 8, 65).cumsum(-1)
    ref = _model(mesh="uniform")
    outs = {}
    for mesh in ("uniform", "shared", "sample"):
        m = _model(mesh=mesh)
        assert all(torch.equal(p, q) for p, q in zip(ref.parameters(), m.parameters()))
        outs[mesh] = m(x)[0]
    assert outs["uniform"].shape == (2, 8, 65)
    # the shared mesh is uniform until it is installed
    assert torch.allclose(outs["uniform"], outs["shared"], atol=1e-4)
    assert not torch.allclose(outs["uniform"], outs["sample"], atol=1e-3)


@pytest.mark.parametrize("mesh,mode", [("sample", "slice"), ("sample", "full"),
                                       ("symmetric", "full")])
@pytest.mark.parametrize("scale", [1.0, 1e4])
def test_T4_no_weights_and_no_input_can_fold_the_mesh(mesh, mode, scale):
    m = _model(mesh=mesh, chart_mode=mode)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(scale)
    for x in (torch.randn(3, 1, 8, 65) * 1e3, torch.zeros(3, 1, 8, 65)):
        _, aux = m(x)
        lo, hi = aux["chart"].det_extrema()
        a, b = a_priori_det_bounds(m.beta, m.cap, mode)
        if mesh == "sample":
            assert float(lo.min()) >= a * 0.999 and float(hi.max()) <= b * 1.001
        assert float(lo.min()) > 0 and aux["chart"].exact_rational_det_inf(0) > 0


def test_gradients_reach_both_stages_and_skip_the_mesh():
    m = _model(mesh="sample")
    u, aux = m(torch.randn(2, 1, 8, 65).cumsum(-1))
    assert not aux["chart"].h.requires_grad
    u.sum().backward()
    assert all(p.grad is not None and bool(torch.isfinite(torch.view_as_real(p.grad)
               if p.grad.is_complex() else p.grad).all()) for p in m.parameters())


def test_masked_output_vanishes_outside_the_domain():
    m = _model(in_fields=2, grid=(16, 16), chart_mode="full", masked=True)
    x = torch.randn(2, 2, 33, 33)
    u, _ = m(x)
    assert float(u[x[:, 0] <= 0].abs().max()) == 0.0


@pytest.mark.parametrize("mesh", ["uniform", "sample"])
def test_decoders_share_parameters_and_agree_at_the_nodes(mesh):
    a, b = _model(mesh=mesh), _model(mesh=mesh, decoder="nonlinear")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    x = torch.randn(2, 1, 8, 24).cumsum(-1)
    if mesh == "uniform":                                          # queries = nodes
        assert torch.allclose(a(x)[0], b(x)[0], atol=1e-5)
    fine = torch.randn(2, 1, 8, 93).cumsum(-1)
    assert not torch.allclose(a(fine)[0], b(fine)[0], atol=1e-3)


def test_the_nonlinear_decoder_leaves_the_linear_space():
    from dagnese_fno.analysis import best_approximation
    x = torch.randn(2, 1, 8, 93).cumsum(-1)
    for dec, inside in (("linear", True), ("nonlinear", False)):
        u = _model(mesh="uniform", decoder=dec)(x)[0].detach()
        gap = float((best_approximation(u, (8, 24)) - u).abs().max() / u.abs().max())
        assert (gap < 1e-5) == inside


def test_invalid_configurations_are_rejected():
    for kw in ({"mesh": "best"}, {"stages": 3}, {"chart_mode": "diag"}, {"mesh": "symmetric"},
               {"decoder": "spline"}):
        with pytest.raises(ValueError):
            _model(**kw)


def test_geofno_transforms_match_direct_summation():
    torch.manual_seed(0)
    m = GeoFNO2d(nodes=(8, 16), latent_grid=(12, 20), width=4, modes=(3, 6), n_layers=3)
    c = torch.randn(2, 4, 6, 6, dtype=torch.cfloat)
    xi = torch.rand(2, 50, 2) * 2 - 1
    k1 = torch.tensor([0, 1, 2, -3, -2, -1.0])
    k2 = torch.arange(6.0)
    ph = math.pi * (xi[..., 0, None, None] * k1[:, None] + xi[..., 1, None, None] * k2)
    mult = torch.tensor([1.0] + [2.0] * 5)
    want = torch.einsum("bckl,bmkl->bmc", c, torch.polar(mult.expand_as(ph), ph)).real
    assert torch.allclose(m._evaluate(c, xi), want, atol=1e-4)
    inv1, inv2, fwd1, fwd2, g = m._latent_dft(xi)
    lat = (inv1 @ c @ inv2).real
    want = m._evaluate(c, g.reshape(1, -1, 2).expand(2, -1, 2)).reshape(2, 12, 20, 4)
    assert torch.allclose(lat.permute(0, 2, 3, 1), want, atol=1e-4)
    back = fwd1 @ (lat.to(torch.cfloat) @ fwd2)
    assert torch.allclose(back[..., 1:], c[..., 1:], atol=1e-4)


def test_geofno_pointwise_and_grid_evaluation_agree():
    torch.manual_seed(0)
    m = GeoFNO2d(nodes=(8, 16), latent_grid=(12, 20), width=4, modes=(3, 6), n_layers=3)
    f = torch.randn(2, 1, 9, 17)
    full, _ = m(f)
    s, t = torch.meshgrid(torch.linspace(-1, 1, 9), torch.linspace(-1, 1, 17), indexing="ij")
    pts = torch.stack([s, t], -1).reshape(1, -1, 2).expand(2, -1, 2)
    part, _ = m(f, pts[:, 40:60])
    assert torch.allclose(full.reshape(2, -1)[:, 40:60], part, atol=1e-5)
    assert float(m.folding(f).max()) == 0.0                        # identity at initialisation


def test_burgers_data_satisfy_the_equation_and_the_quadrature_has_converged():
    nu = 0.05
    d = burgers_dataset(nu, 2, nx=201, nt=41, seed=3)
    r = burgers_dataset(nu, 2, nx=201, nt=41, seed=3, n_quad=2048)
    assert float((d["u"] - r["u"]).abs().max()) < 2e-3
    u = d["u"].double()
    dt, dx = 1 / 40, 2 / 200
    ut = (u[:, 2:, 1:-1] - u[:, :-2, 1:-1]) / (2 * dt)
    c = u[:, 1:-1]
    ux = (c[..., 2:] - c[..., :-2]) / (2 * dx)
    uxx = (c[..., 2:] - 2 * c[..., 1:-1] + c[..., :-2]) / dx**2
    res = ut + c[..., 1:-1] * ux - nu * uxx
    assert float(res[:, 8:].abs().mean() / ut[:, 8:].abs().mean()) < 0.05
    assert torch.allclose(d["u"][..., 0], d["u"][..., -1], atol=1e-5)


def test_screened_solver_reproduces_a_one_dimensional_layer():
    n, delta = 129, 0.1
    mask = np.zeros((n, n), dtype=bool)
    mask[32:97, 1:-1] = True
    u = solve_screened(mask, np.ones((n, n)), delta)
    x = np.linspace(-1, 1, n)
    half = x[97]                                       # first node outside: u = 0 there
    want = 1 - np.cosh(x / delta) / np.cosh(half / delta)
    assert np.abs(u[32:97, n // 2] - want[32:97]).max() < 5e-3


def test_every_screened_sample_has_its_own_domain():
    d = screened_dataset(0.05, 4, fine=65, seed=0)
    masks = d["distance"] > 0
    assert all(bool((masks[i] != masks[j]).any()) for i in range(4) for j in range(i))
    assert float(d["u"][~masks].abs().max()) == 0.0
    assert d["u"].shape == (4, 33, 33)


@pytest.mark.parametrize("rows", [8, 9, 11, 16])
def test_spectral_layer_keeps_its_symbol_on_coarse_grids(rows):
    """Fewer than 2 * modes1 rows: every resolved frequency keeps its own weight.

    Up to 1.2.0 the two mode blocks overlapped there and the second one overwrote the
    first, with weights shifted in frequency.
    """
    torch.manual_seed(0)
    layer = SpectralConv2d(1, 1, 6, 3).double()

    def field(h):
        x, y = torch.meshgrid(torch.arange(h, dtype=torch.float64) / h,
                              torch.arange(16, dtype=torch.float64) / 16, indexing="ij")
        t = 2 * torch.pi
        return (torch.cos(t * (2 * x + y)) + 0.5 * torch.sin(t * (-3 * x + 2 * y))
                + 0.3 * torch.cos(t * x))[None, None]

    fine = layer(field(8 * rows))[:, :, ::8]
    assert torch.allclose(layer(field(rows)), fine, atol=1e-12)


def test_chart_override_replaces_the_mesh_the_model_would_build():
    """The diagnostic gives a trained operator an oracle chart; everything else stays."""
    from dagnese_fno.analysis import oracle_chart

    torch.manual_seed(0)
    m = _model(mesh="sample")
    x = torch.randn(2, 1, 8, 65).cumsum(-1)
    u, aux = m(x)
    oracle = oracle_chart(x.detach()[:, 0], (8, 24), mode="slice", smooth=1)
    with torch.no_grad():
        u2, aux2 = m(x, chart_override=oracle)
    assert aux2["chart"] is oracle
    assert u2.shape == u.shape and torch.isfinite(u2).all()
    assert not torch.allclose(u2, u.detach(), atol=1e-6)
    with pytest.raises(ValueError, match="override"):
        m_uniform = _model(mesh="uniform")
        m_uniform(x, chart_override=oracle)
