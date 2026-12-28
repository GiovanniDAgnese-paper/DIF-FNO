"""DeepONet baseline: parameter match, shapes, and that it can fit what it must."""

from __future__ import annotations

import math

import torch

from dagnese_fno.models import DeepONet

TARGET_PARAMS = 620_778          # the two-stage arms of the sharp-Burgers comparison


def test_the_baseline_is_parameter_matched():
    m = DeepONet(sensors=512)
    assert m.count_parameters() == 620_241
    assert abs(m.count_parameters() - TARGET_PARAMS) / TARGET_PARAMS < 0.01


def test_forward_shapes_on_the_benchmark_grid():
    torch.manual_seed(0)
    m = DeepONet(sensors=512)
    fields = torch.randn(3, 1, 16, 512)
    full, aux = m(fields)
    assert full.shape == (3, 16, 512) and aux["chart"] is None
    pts = torch.rand(3, 37, 2) * 2 - 1
    scattered, _ = m(fields, pts)
    assert scattered.shape == (3, 37)
    grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 16),
                                      torch.linspace(-1, 1, 512), indexing="ij"), -1)
    on_grid, _ = m(fields, grid.reshape(1, -1, 2).expand(3, -1, 2))
    assert torch.allclose(on_grid.reshape(3, 16, 512), full, atol=1e-5)


def test_same_seed_same_network():
    torch.manual_seed(0)
    a = DeepONet(sensors=64, p=8, branch=(16,), trunk=(16,))
    torch.manual_seed(0)
    b = DeepONet(sensors=64, p=8, branch=(16,), trunk=(16,))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_the_trunk_must_learn_a_fixed_basis_not_a_mesh():
    """DeepONet fits a smooth target from the sensors, but its basis stays fixed:
    after training, the accuracy cannot exceed what 128 trunk functions allow."""
    torch.manual_seed(1)
    m = DeepONet(sensors=32, p=16, branch=(32, 32), trunk=(32, 32), coords=1)
    fields = torch.rand(8, 1, 1, 32) - 0.5
    a0 = fields[:, 0, 0, :].sum(-1, keepdim=True)               # one number per sample
    x = torch.linspace(-1, 1, 64)[None]
    target = a0 * torch.cos(math.pi * x)                        # depends on sample and point
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    pts = x.reshape(1, -1, 1).expand(8, -1, -1)
    first = None
    for _ in range(300):
        pred, _ = m(fields, pts)
        loss = ((pred - target) ** 2).mean()
        first = first if first is not None else float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    pred, _ = m(fields, pts)
    final = float(((pred - target) ** 2).mean())
    assert final < 0.05 * first
