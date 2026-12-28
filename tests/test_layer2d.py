"""The 2-D travelling shock: exact identities, heterogeneous parameters, and what
an oracle chart makes of the data."""

from __future__ import annotations

import math

import pytest
import torch

from dagnese_fno.analysis import oracle_chart
from dagnese_fno.data import layer2d_dataset, layer_solution


def _params(n: int, seed: int = 3) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    dt = torch.float64
    theta = math.pi * torch.rand(n, generator=gen, dtype=dt)
    c = -0.6 + 1.2 * torch.rand(n, generator=gen, dtype=dt)
    b = 0.2 + 0.4 * torch.rand(n, generator=gen, dtype=dt)
    nu = torch.exp(torch.empty(n, dtype=dt).uniform_(math.log(4e-3), math.log(2e-2),
                                                     generator=gen))
    return theta, c, b, nu


def test_solution_is_the_initial_condition_translated():
    """u(., t) = u0(. - b t n); equivalently, the offset advances by b t (exact in float64)."""
    theta, c, b, nu = _params(4)
    x = torch.linspace(-1, 1, 41, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    t = 0.7
    u = layer_solution(theta, c, b, nu, xx, yy, t)
    moved = layer_solution(theta, c + b * t, b, nu, xx, yy, 0.0)
    assert u.shape == (4, 41, 41)
    assert torch.allclose(u, moved, atol=1e-12)


def test_the_profile_satisfies_the_burgers_balance():
    """(u - b) du/dxi = nu d2u/dxi2 identically in xi = x.n; with u_t = -b du/dxi this is the PDE."""
    theta, c, b, nu = _params(6)
    z = torch.linspace(-1.5, 1.5, 997, dtype=torch.float64) + 0.001 * torch.arange(997)
    u = layer_solution(theta, c, b, nu, z[None], torch.zeros_like(z), 0.3)
    arg = torch.cos(theta)[:, None] * z[None] - c[:, None] - b[:, None] * 0.3   # xi - c - b t
    sech = 1 / torch.cosh(arg / (2 * nu[:, None]))
    d1 = (-sech**2 / (2 * nu[:, None]))[:, None]                 # du/dxi, (S, 1, P)
    d2 = (sech**2 * torch.tanh(arg / (2 * nu[:, None]))
          / (2 * nu[:, None] ** 2))[:, None]                     # d2u/dxi2
    bb, nn = b.reshape(-1, 1, 1), nu.reshape(-1, 1, 1)
    residual = (u - bb) * d1 - nn * d2
    assert (residual.abs() <= 1e-9 * (nn * d2).abs().clamp_min(1 / nn)).all()


def test_shapes_ranges_and_determinism():
    d1 = layer2d_dataset(n_samples=7, fine=32, seed=5)
    d2 = layer2d_dataset(n_samples=7, fine=32, seed=5)
    d3 = layer2d_dataset(n_samples=7, fine=32, seed=6)
    for k in ("u", "u0", "fields", "theta", "c", "b", "nu"):
        assert torch.equal(d1[k], d2[k])
    assert not torch.equal(d1["u"], d3["u"])
    assert d1["u"].shape == (7, 2, 32, 32) and d1["fields"].shape == (7, 2, 32, 32)
    assert torch.equal(d1["fields"][:, 0], d1["u0"])
    assert torch.isfinite(d1["u"]).all() and (d1["u"].abs() <= 1.61).all()
    assert ((d1["theta"] >= 0) & (d1["theta"] < math.pi)).all()
    assert (d1["c"].abs() <= 0.6 + 1e-6).all()
    assert ((d1["b"] >= 0.2) & (d1["b"] <= 0.6)).all()
    assert ((d1["nu"] >= 4e-3) & (d1["nu"] <= 2e-2)).all()


def test_the_front_is_sharp_and_heterogeneous():
    d = layer2d_dataset(n_samples=40, fine=128, seed=1)
    assert d["x"].shape[0] == 128
    sx = (d["u"][:, 0, 1:, :] - d["u"][:, 0, :-1, :]).abs().amax(dim=(1, 2)).double()
    sy = (d["u"][:, 0, :, 1:] - d["u"][:, 0, :, :-1]).abs().amax(dim=(1, 2)).double()
    slope = torch.maximum(sx, sy)
    # a front parallel to one axis hides from that axis but not from the other
    assert (slope > 0.25).all()                                  # every sample has a front
    assert float(slope.std() / slope.mean()) > 0.1               # widths differ per sample


def test_oracle_chart_clusters_nodes_at_the_front():
    d = layer2d_dataset(n_samples=8, fine=128, seed=2)
    u = d["u"][:, 1].double()                                    # the t = 1 slice
    chart = oracle_chart(u, (32, 32), mode="full")
    y1, y2 = chart.nodes()
    nx, ny = torch.cos(d["theta"])[:, None, None], torch.sin(d["theta"])[:, None, None]
    front = nx * y1 + ny * y2 - (d["c"] + d["b"])[:, None, None]
    frac_chart = (front.abs() < 0.12).double().mean(dim=(1, 2))
    g = torch.linspace(-1, 1, 32, dtype=torch.float64)
    z1, z2 = torch.meshgrid(g, g, indexing="ij")
    front_u = nx * z1 + ny * z2 - (d["c"] + d["b"])[:, None, None]
    frac_unif = (front_u.abs() < 0.12).double().mean(dim=(1, 2))
    assert (frac_chart > 1.8 * frac_unif).all()


@pytest.mark.parametrize("mesh", ["uniform", "sample"])
def test_the_model_consumes_the_layer_data(mesh):
    from dagnese_fno.models import AdaptiveChartOperator

    d = layer2d_dataset(n_samples=4, fine=16, seed=0)
    torch.manual_seed(0)
    m = AdaptiveChartOperator(in_fields=2, grid=(8, 16), width=6, modes=(3, 5), n_layers=2,
                              mesh=mesh, chart_mode="full", padding=(2, 2))
    fk = d["fields"][:2].clone()
    fk[:, 1] = 1.0
    pred, aux = m(fk)
    assert pred.shape == (2, 16, 16) and torch.isfinite(pred).all()
    assert float(aux["chart"].det_extrema()[0].min()) > 0
