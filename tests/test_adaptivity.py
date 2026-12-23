"""T1, T2, T5: when adaptivity pays, checked against direct computation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dagnese_fno.analysis import (
    adaptivity_index,
    best_approximation_floor,
    optimal_linear_floor,
    relative_errors,
    representation_study,
    round_trip,
)
from dagnese_fno.geometry.closed_form import (
    equidistributing_chart,
    identity_map,
    regularised_density,
)

D = torch.float64


def _interp_error_sq(f, nodes: np.ndarray, k: int = 24) -> float:
    """Squared L2 interpolation error on the given nodes (Gauss quadrature on every cell)."""
    z, w = np.polynomial.legendre.leggauss(k)
    a, b = nodes[:-1, None], nodes[1:, None]
    x = 0.5 * (a + b) + 0.5 * (b - a) * z
    lin = f(a) + (f(b) - f(a)) * (x - a) / (b - a)
    return float((((f(x) - lin) ** 2) @ w * 0.5 * (b - a)[:, 0]).sum())


def _nodes(density: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(x))])
    return np.interp(np.linspace(0, 1, n + 1), c / c[-1], x)


def test_T1_exact_leading_constants():
    """N^4 E|u - I u|^2 converges to the three constants of T1 (random layer position)."""
    x = np.linspace(-1, 1, 40001)
    shifts = np.linspace(-0.5, 0.5, 9)
    eps = 0.15
    fs = [lambda z, c=c: np.tanh((z - c) / eps) for c in shifts]
    d2 = np.stack([-2 / eps**2 * np.tanh((x - c) / eps) / np.cosh((x - c) / eps) ** 2
                   for c in shifts])
    env = np.sqrt((d2**2).mean(0))
    mean = lambda y: np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / 2  # noqa: E731
    lead = 2.0**5 / 120                                # |Omega|^4/120 times |Omega| from the mean
    uni = lead * np.mean([mean(d**2) for d in d2])
    sha = lead * mean(env**0.4) ** 5
    per = lead * np.mean([mean(np.abs(d) ** 0.4) ** 5 for d in d2])
    n = 800
    grid = np.linspace(-1, 1, n + 1)
    e_uni = np.mean([_interp_error_sq(f, grid) for f in fs]) * n**4
    e_sha = np.mean([_interp_error_sq(f, _nodes(env**0.4 + 1e-6, x, n)) for f in fs]) * n**4
    e_per = np.mean([_interp_error_sq(f, _nodes(np.abs(d) ** 0.4 + 1e-6, x, n))
                     for f, d in zip(fs, d2)]) * n**4
    assert e_uni == pytest.approx(uni, rel=0.01)
    assert e_sha == pytest.approx(sha, rel=0.03)
    assert e_per == pytest.approx(per, rel=0.05)
    assert per < sha < uni
    u = torch.tensor(np.stack([f(x[::10]) for f in fs]))[:, None]
    idx = adaptivity_index(u, float(x[10] - x[0]))
    assert idx.gain_sample == pytest.approx(math.sqrt(uni / per), rel=0.02)
    assert idx.gain_shared == pytest.approx(math.sqrt(uni / sha), rel=0.02)
    assert idx.gain_sample >= idx.gain_shared >= 1.0


def test_T1_shared_gain_is_one_for_translation_invariant_ensembles():
    """All shifts of one profile: the optimal shared mesh is the uniform one."""
    n = 256
    x = 2 * torch.arange(n, dtype=D) / n - 1
    prof = torch.tanh(torch.sin(math.pi * x) / 0.1)
    u = torch.stack([torch.roll(prof, k) for k in range(n)])[:, None]
    wrap = torch.cat([u[..., -1:], u, u[..., :1]], -1)
    idx = adaptivity_index(wrap, 2 / n)
    assert idx.gain_shared == pytest.approx(1.0, abs=1e-9)
    assert idx.gain_sample > 3.0


def test_T2_floor_bounds_every_nodal_vector_and_is_attained():
    gen = torch.Generator().manual_seed(0)
    u = torch.randn(3, 33, 65, generator=gen, dtype=D).cumsum(-1).cumsum(-2)
    floor = best_approximation_floor(u, (9, 17))
    trip = relative_errors(round_trip(u, identity_map(3, (9, 17), u)), u)
    assert bool((floor <= trip + 1e-12).all())
    from dagnese_fno.analysis import best_approximation
    best = best_approximation(u, (9, 17))
    noise = round_trip(u + torch.randn_like(u), identity_map(3, (9, 17), u))
    noise = best_approximation(noise, (9, 17)) * 1e-2
    assert bool((relative_errors(best + noise, u) >= floor).all())


def test_T2_masked_floor_matches_dense_least_squares():
    gen = torch.Generator().manual_seed(1)
    u = torch.randn(2, 17, 17, generator=gen, dtype=D)
    x = torch.linspace(-1, 1, 17, dtype=D)
    s, t = torch.meshgrid(x, x, indexing="ij")
    chi = torch.stack([(s**2 + t**2 < 0.6).double(), (s + t < 0.3).double()])
    u = u * chi
    got = best_approximation_floor(u, (6, 6), chi)
    hat = (1 - (x[:, None] - torch.linspace(-1, 1, 6, dtype=D)).abs() * 2.5).clamp_min(0)
    a = torch.einsum("ip,jq->ijpq", hat, hat).reshape(289, 36)
    for k in range(2):
        m = chi[k].reshape(-1, 1) * a
        sol = m @ torch.linalg.pinv(m) @ u[k].reshape(-1)
        want = float((u[k].reshape(-1) - sol).norm() / u[k].norm())
        assert float(got[k]) == pytest.approx(want, rel=1e-5)


def test_T2_no_linear_reconstruction_beats_the_singular_value_floor():
    gen = torch.Generator().manual_seed(2)
    u = torch.randn(40, 1, 64, generator=gen, dtype=D).cumsum(-1)
    u = u / u.norm(dim=-1, keepdim=True)               # unit norms: relative = absolute
    floor = optimal_linear_floor(u, 8).pow(2).mean()
    for basis in (torch.randn(64, 8, generator=gen, dtype=D),
                  torch.stack([torch.cos(math.pi * k * (torch.arange(64) + 0.5) / 64)
                               for k in range(8)], 1).double()):
        q = torch.linalg.qr(basis)[0]
        assert relative_errors((u @ q) @ q.T, u).pow(2).mean() >= floor


@pytest.mark.parametrize("n", [8, 32])
def test_T2_separation_for_a_travelling_layer(n):
    """Any linear reconstruction >= (8n)^{-1/2}; adaptive interpolation <= 16 n^{-2}, all nu."""
    for nu in (1 / (10 * n), 1e-4):
        p = 2**17
        x = -1 + 2 * torch.arange(p, dtype=D) / p
        prof = torch.tanh(x / nu) - x * math.tanh(1 / nu)
        power = 2 * (torch.fft.rfft(prof).abs() / p) ** 2      # one eigenvalue; doubly degenerate
        eig = torch.repeat_interleave(power[1:], 2).sort(descending=True)[0]
        assert float(eig[n:].sum()) >= 1 / (8 * n)
        q = np.linspace(0, 1, n // 2 + 1)
        half = -nu * np.log1p(-q * -math.expm1(-1 / nu))
        half[-1] = 1.0
        mesh = np.concatenate([-half[:0:-1], half])
        f = lambda z, v=nu: np.tanh(z / v) - z * math.tanh(1 / v)  # noqa: E731
        s = np.linspace(mesh[:-1], mesh[1:], 400)
        assert np.abs(np.interp(s, mesh, f(mesh)) - f(s)).max() <= 16 / n**2


def test_T5_safety_blend_limits_the_damage_of_a_wrong_monitor():
    """A monitor concentrated in the wrong place costs at most (1 - beta)^{-2}."""
    x = torch.linspace(-1, 1, 4001, dtype=D)
    u = torch.sin(3 * math.pi * x)[None, None].expand(1, 4001, -1)[:, :3].contiguous()
    wrong = torch.exp(-((x - 0.7) / 0.05) ** 2).expand(1, 3, -1)
    ref = relative_errors(round_trip(u, identity_map(1, (3, 257), u)), u)
    for beta in (0.3, 0.5, 0.8):
        rho = regularised_density(wrong, beta=beta, cap=None, mode="slice")
        err = relative_errors(round_trip(u, equidistributing_chart(rho, (3, 257), "slice")), u)
        assert float(err / ref) <= (1 - beta) ** -2 * 1.02


def test_representation_study_orders_the_meshes():
    x = torch.linspace(-1, 1, 257, dtype=D)
    c = torch.linspace(-0.6, 0.6, 12, dtype=D)
    u = torch.tanh((x - c[:, None]) / 0.02)[:, None].expand(-1, 4, -1).contiguous()
    r = representation_study(u, (4, 32), "slice")
    assert r["per_sample"] < 0.2 * r["uniform"] and r["floor"] <= r["uniform"]
    assert r["gain_shared"] < 2 < r["gain_per_sample"]
