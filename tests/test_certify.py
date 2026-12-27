"""T6: interval certificates of trained charts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dagnese_fno.geometry import (
    DagneseTriangularChart,
    grid_certificate,
    resolution_certificate,
)
from dagnese_fno.geometry.certify import Interval, _mean_upper, logit_enclosure


def _grid(n: int, dtype=torch.float32) -> torch.Tensor:
    t = torch.linspace(-1, 1, n, dtype=dtype)
    return torch.stack(torch.meshgrid(t, t, indexing="ij"), -1)


def _chart(scale: float, seed: int = 0, **kw) -> DagneseTriangularChart:
    torch.manual_seed(seed)
    c = DagneseTriangularChart(identity_init=False, **kw)
    with torch.no_grad():
        for net in c.nets:
            for p in net[-1].parameters():
                p.mul_(scale)
    return c


def test_interval_operations_enclose_exact_values():
    rng = np.random.default_rng(0)
    a, b = np.sort(rng.normal(size=(2, 2000)) * 3, axis=0), np.sort(rng.normal(size=(2, 2000)), 0)
    x, y = Interval(a[0], a[1]), Interval(b[0], b[1])
    for lam in (0.0, 0.3, 1.0):
        p = np.clip(a[0] + lam * (a[1] - a[0]), a[0], a[1])
        q = np.clip(b[0] + (1 - lam) * (b[1] - b[0]), b[0], b[1])
        assert (x + y).contains(p + q) and (x * y).contains(p * q) and (x - y).contains(p - q)
        assert x.tanh().contains(np.tanh(p)) and x.exp().contains(np.exp(p))
        assert x.sin().contains(np.sin(p)) and x.cos().contains(np.cos(p))
        assert x.square().contains(p * p)
    w = rng.normal(size=(7, 5))
    v = Interval(a[0][:5], a[1][:5])
    assert v.matvec(w).contains(w @ (0.5 * (a[0][:5] + a[1][:5])))


@pytest.mark.parametrize("closed", [False, True])
def test_node_average_bound_holds_for_every_finer_grid(closed):
    cells = np.linspace(0, 1, 65)
    f = lambda x: np.exp(np.sin(7 * x) - x)  # noqa: E731
    df = lambda x: f(x) * (7 * np.cos(7 * x) - 1)  # noqa: E731
    dense = np.linspace(cells[:-1], cells[1:], 200)
    up, fall = f(dense).max(0) + 1e-3, np.maximum(-df(dense), 0).max(0) + 1e-2
    for n_min in (8, 31, 64):
        bound = _mean_upper(up, fall, n_min, closed)
        for n in range(n_min, n_min + 200):
            nodes = np.arange(n) / (n - 1 if closed else n)
            assert f(nodes).mean() <= bound


def test_T6_logit_enclosure_is_sound_and_converges():
    c = _chart(2.0)
    pts = torch.rand(4000, 2, dtype=torch.float64)
    z = c.double().nets[0](c._features(2 * pts - 1)).detach().numpy()
    widths = []
    for m in (16, 32, 64):
        enc = logit_enclosure(c, m)
        i = np.minimum((pts.numpy() * m).astype(int), m - 1)
        assert np.all(enc.lo[i[:, 0], i[:, 1]] <= z) and np.all(z <= enc.hi[i[:, 0], i[:, 1]])
        widths.append(enc.width.max())
    assert widths[0] > 2.5 * widths[1] or widths[1] > 2.5 * widths[2]    # better than first order


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0])
def test_T6_one_certificate_covers_every_resolution(scale):
    c = _chart(scale, seed=3)
    cert = resolution_certificate(c, n_min=32, n_cells=64)
    c = c.double()                                     # T6 is a statement in exact arithmetic
    exact = [float(grid_certificate(c, _grid(n, torch.float64))) for n in (32, 47, 64, 101)]
    assert 0 < cert.det_lower_bound <= min(exact) + 1e-12
    single = float(grid_certificate(c.float(), _grid(64)))      # float32 execution: rounding only
    assert abs(single - exact[2]) < 1e-3
    if scale == 0.0:
        assert cert.det_lower_bound > 0.999


def test_T6_composed_and_conditional_charts():
    c = _chart(0.3, seed=1, n_layers=2, latent_dim=2)
    box = (np.array([-0.1, 0.2]), np.array([0.1, 0.3]))
    cert = resolution_certificate(c, n_min=32, n_cells=32, code_box=box)
    gen = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor(box[0]), torch.tensor(box[1])
    for _ in range(4):
        code = (lo + (hi - lo) * torch.rand(2, generator=gen, dtype=torch.float64)).float()
        assert cert.det_lower_bound <= float(grid_certificate(c, _grid(33), code[None])) + 1e-4
    with pytest.raises(ValueError):
        resolution_certificate(c, n_min=32, n_cells=32)


def test_grid_certificate_is_far_above_the_parameter_free_floor():
    c = _chart(1.0)
    assert float(grid_certificate(c, _grid(32))) > 1e4 * c.min_increment**2


def test_non_tanh_charts_are_rejected():
    with pytest.raises(NotImplementedError):
        resolution_certificate(DagneseTriangularChart(activation="silu"), n_cells=16)
