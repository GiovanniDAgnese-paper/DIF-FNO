r"""When does mesh adaptivity pay?  Quantities computed **before** any training.

Everything in this module is a functional of the *data*; no network appears.

T1 (exact leading constants).  Let :math:`u` be a random :math:`C^2` function on
an interval of length :math:`|\Omega|`, interpolated piecewise linearly on the
``N`` cells of a mesh with density :math:`\rho` (mean one).  Then

.. math::
    N^4\,\mathbb E\|u-I_\rho u\|_{L^2}^2 \;\longrightarrow\;
    \tfrac{|\Omega|^4}{120}\,\mathbb E\int |u''|^2\rho^{-4} .

Optimising over nothing (uniform mesh), over one mesh for the whole
distribution (*shared* chart) and over one mesh per realisation (*per-sample*
chart) gives three constants, the quasi-norms

.. math::
    \|M\|_{2},\qquad \|M\|_{2/5},\qquad
    \big(\mathbb E\|u''\|_{2/5}^2\big)^{1/2},
    \qquad M(x)=\big(\mathbb E|u''(x)|^2\big)^{1/2},

ordered from largest to smallest.  Their ratios are the **adaptivity indices**
returned by :func:`adaptivity_index`.

T2 (floor).  An operator that outputs nodal values on a fixed grid and
reconstructs linearly takes values in a fixed finite-dimensional space ``V``;
its error on a sample ``u`` is at least ``dist(u, V)`` *for every value of its
weights*.  :func:`best_approximation_floor` computes that distance exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ..geometry.closed_form import (
    SymmetricMap,
    TriangularMap,
    curvature_monitor,
    equidistributing_chart,
    identity_map,
    regularised_density,
    sample_bilinear,
    smooth_monitor,
    symmetric_chart,
)

__all__ = [
    "AdaptivityIndex",
    "adaptivity_index",
    "relative_errors",
    "round_trip",
    "best_approximation",
    "best_approximation_floor",
    "optimal_linear_floor",
    "representation_study",
    "oracle_chart",
    "shared_oracle_chart",
]


def relative_errors(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample relative :math:`L^2` error over the last two axes."""
    num = (pred - target).pow(2).sum(dim=(-2, -1))
    return (num / target.pow(2).sum(dim=(-2, -1))).sqrt()


# --------------------------------------------------------------------------- #
# T1: the indices
# --------------------------------------------------------------------------- #
@dataclass
class AdaptivityIndex:
    """Leading-order :math:`L^2` interpolation constants and their ratios.

    ``gain_shared`` is the factor by which the best *shared* chart reduces the
    leading error constant of the uniform grid, ``gain_sample`` the factor for
    the best *per-sample* chart, ``heterogeneity`` their ratio: how much is lost
    by giving every sample the same mesh.  All three are ``>= 1`` by T1.
    """

    uniform: float
    shared: float
    per_sample: float
    gain_shared: float
    gain_sample: float
    heterogeneity: float

    def to_dict(self) -> dict:
        return asdict(self)


def _quasi_norm(x: torch.Tensor, q: float) -> torch.Tensor:
    return x.abs().pow(q).mean(dim=-1).pow(1.0 / q)


def adaptivity_index(u: torch.Tensor, spacing: float) -> AdaptivityIndex:
    r"""Indices of T1 for a sample ``u`` of shape ``(S, n1, n2)``.

    The adaptation acts on the last axis; rows (e.g. time levels) are treated as
    independent one-dimensional problems sharing the ``N`` nodes, and their
    squared errors are averaged.
    """
    u = u.double()
    d2 = (u[..., 2:] - 2 * u[..., 1:-1] + u[..., :-2]) / spacing**2
    uniform = d2.pow(2).mean().sqrt()
    envelope = d2.pow(2).mean(dim=0).sqrt()
    shared = _quasi_norm(envelope, 0.4).pow(2).mean().sqrt()
    per_sample = _quasi_norm(d2, 0.4).pow(2).mean().sqrt()
    return AdaptivityIndex(
        uniform=float(uniform), shared=float(shared), per_sample=float(per_sample),
        gain_shared=float(uniform / shared), gain_sample=float(uniform / per_sample),
        heterogeneity=float(shared / per_sample),
    )


# --------------------------------------------------------------------------- #
# T2: floors
# --------------------------------------------------------------------------- #
def best_approximation(u: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Orthogonal projection onto piecewise-bilinear functions of a uniform grid.

    Orthogonality is with respect to the discrete :math:`L^2` inner product of
    the evaluation grid, i.e. exactly the norm in which errors are reported.  An
    axis on which both grids coincide is left untouched.
    """
    out = u.double()
    for axis, n in ((-2, grid[0]), (-1, grid[1])):
        p = u.shape[axis]
        if n == p:
            continue
        x = torch.linspace(-1, 1, p, dtype=torch.float64)[:, None]
        k = torch.linspace(-1, 1, n, dtype=torch.float64)[None]
        hat = (1 - (x - k).abs() * (n - 1) / 2).clamp_min(0.0)
        q, _ = torch.linalg.qr(hat)
        if axis == -1:
            out = (out @ q) @ q.T
        else:
            out = q @ (q.T @ out)
    return out


def best_approximation_floor(u: torch.Tensor, grid: tuple[int, int],
                             factor: torch.Tensor | None = None, max_iter: int = 5000,
                             tol: float = 1e-7) -> torch.Tensor:
    r"""Per-sample lower bound (T2) on the relative error of *any* operator on ``grid``.

    Without ``factor`` the projection is computed directly.  With a known
    ``factor`` :math:`\chi` multiplying the reconstruction the admissible space is
    :math:`\chi V`, different for every sample; its distance is computed by
    conjugate gradients on the normal equations.  The residual decreases
    monotonically *to* the distance, so the iteration is stopped only when 25
    further steps change it by less than ``tol`` relatively, and an exception is
    raised if that does not happen.
    """
    if factor is None:
        return relative_errors(best_approximation(u, grid), u.double())
    chi = factor.double()
    y = u.double()

    def hat(p: int, n: int) -> torch.Tensor:
        x = torch.linspace(-1, 1, p, dtype=torch.float64)[:, None]
        k = torch.linspace(-1, 1, n, dtype=torch.float64)[None]
        return (1 - (x - k).abs() * (n - 1) / 2).clamp_min(0.0)

    q1 = torch.linalg.qr(hat(y.shape[-2], grid[0]))[0]
    q2 = torch.linalg.qr(hat(y.shape[-1], grid[1]))[0]

    def fwd(c: torch.Tensor) -> torch.Tensor:
        return chi * (q1 @ c @ q2.T)

    def adj(r: torch.Tensor) -> torch.Tensor:
        return q1.T @ (chi * r) @ q2

    def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum(dim=(-2, -1), keepdim=True)

    c = torch.zeros(y.shape[0], grid[0], grid[1], dtype=torch.float64)
    r = y.clone()
    s = adj(r)
    p, gamma = s, dot(s, s)
    last = dot(r, r)
    for it in range(1, int(max_iter) + 1):
        ap = fwd(p)
        alpha = gamma / dot(ap, ap).clamp_min(1e-300)
        c, r = c + alpha * p, r - alpha * ap
        s = adj(r)
        new = dot(s, s)
        p, gamma = s + (new / gamma.clamp_min(1e-300)) * p, new
        if it % 25 == 0:
            now = dot(r, r)
            if bool(((last - now) <= tol * now).all()):
                break
            last = now
    else:
        raise RuntimeError(f"the projection did not converge in {max_iter} iterations")
    return (dot(r, r) / dot(y, y)).sqrt().reshape(-1)


def optimal_linear_floor(u: torch.Tensor, n: int, fit: torch.Tensor | None = None
                         ) -> torch.Tensor:
    r"""Per-sample error of the *best possible* ``n``-dimensional linear reconstruction.

    Rows of ``u`` (last axis) are projected onto the ``n`` leading left singular
    vectors of the rows of ``fit`` (default: of ``u`` itself).  With ``fit=None`` the
    subspace is optimal in mean square for the very samples it is scored on
    (Eckart--Young), so no fixed reconstruction basis -- hat functions, Fourier
    modes, splines or a learned DeepONet trunk -- with ``n`` coefficients per row
    can have a smaller mean-square error on them.
    """
    x = u.double()
    y = (x if fit is None else fit.double()).reshape(-1, u.shape[-1])
    _, vec = torch.linalg.eigh(y.T @ y)
    basis = vec[:, -int(n):]
    return relative_errors((x @ basis) @ basis.T, x)


# --------------------------------------------------------------------------- #
# Representation error of a chart
# --------------------------------------------------------------------------- #
def round_trip(u: torch.Tensor, chart: TriangularMap | SymmetricMap) -> torch.Tensor:
    """``P^{-1} P u``: sample at the chart nodes, reconstruct on the physical grid."""
    v = sample_bilinear(u, *chart.nodes())
    x1 = torch.linspace(-1, 1, u.shape[-2], dtype=u.dtype)
    x2 = torch.linspace(-1, 1, u.shape[-1], dtype=u.dtype)
    return sample_bilinear(v, *chart.inverse_tensor(x1, x2))


def oracle_chart(u: torch.Tensor, grid: tuple[int, int], mode: str = "full", beta: float = 0.8,
                 cap: float | None = 30.0, smooth: int = 2, symmetric: bool = False,
                 source: tuple[int, int] | None = None) -> TriangularMap | SymmetricMap:
    """Closed-form chart of the solution's own monitor.

    ``source`` restricts the monitor to samples of ``u`` on a coarser grid -- what
    a first pass that is exact at its own nodes could provide.
    """
    v = u
    if source is not None and tuple(source) != tuple(u.shape[-2:]):
        s = torch.linspace(-1, 1, source[0], dtype=u.dtype)
        t = torch.linspace(-1, 1, source[1], dtype=u.dtype)
        s, t = torch.meshgrid(s, t, indexing="ij")
        b = u.shape[0]
        v = sample_bilinear(u, s.expand(b, *source), t.expand(b, *source))
        smooth = min(smooth, 1)
    n1, n2 = v.shape[-2:]
    m = curvature_monitor(v, (2.0 / (n1 - 1), 2.0 / (n2 - 1)), mode=mode, smooth=smooth)
    rho = regularised_density(m, beta=beta, cap=cap, mode=mode)
    if symmetric:
        return symmetric_chart(rho, grid)
    return equidistributing_chart(rho, grid, mode=mode)


def shared_oracle_chart(u: torch.Tensor, grid: tuple[int, int], mode: str = "full",
                        beta: float = 0.8, cap: float | None = 30.0) -> TriangularMap:
    r"""The optimal *shared* chart of T1: equidistributes :math:`M^{2q/p}`, one mesh for all."""
    n1, n2 = u.shape[-2:]
    q = 0.4 if mode == "slice" else 2.0 / 3.0
    m = curvature_monitor(u, (2.0 / (n1 - 1), 2.0 / (n2 - 1)), mode=mode, smooth=0)
    env = m.pow(1.0 / q).pow(2).mean(dim=0, keepdim=True).sqrt().pow(q)
    env = smooth_monitor(env, 2, axes=(-1,) if mode == "slice" else (-2, -1))
    rho = regularised_density(env, beta=beta, cap=cap, mode=mode)
    c = equidistributing_chart(rho, grid, mode=mode)
    b = u.shape[0]
    return TriangularMap(c.g.expand(b, -1), c.h.expand(b, -1, -1))


def representation_study(u: torch.Tensor, grid: tuple[int, int], mode: str = "full",
                         beta: float = 0.8, cap: float | None = 30.0,
                         symmetric: bool = False, factor: torch.Tensor | None = None) -> dict:
    """Mean relative representation errors of the competing meshes on one data set.

    ``floor`` is the T2 lower bound; the chart entries are what the bilinear
    reconstruction of a *perfect* operator would score.  ``factor`` is a known
    field that multiplies every reconstruction (the domain mask).
    """
    u = u.double()
    b = u.shape[0]
    fac = 1.0 if factor is None else factor.double()
    err = {
        "uniform": relative_errors(fac * round_trip(u, identity_map(b, grid, u)), u),
        "floor": best_approximation_floor(u, grid, factor),
        "shared": relative_errors(
            fac * round_trip(u, shared_oracle_chart(u, grid, mode, beta, cap)), u),
        "per_sample": relative_errors(
            fac * round_trip(u, oracle_chart(u, grid, mode, beta, cap, symmetric=symmetric)), u),
        "per_sample_coarse_monitor": relative_errors(
            fac * round_trip(u, oracle_chart(u, grid, mode, beta, cap, symmetric=symmetric,
                                       source=grid)), u),
    }
    out = {k: float(v.mean()) for k, v in err.items()}
    out["gain_shared"] = out["uniform"] / out["shared"]
    out["gain_per_sample"] = out["uniform"] / out["per_sample"]
    out["gain_per_sample_coarse_monitor"] = out["uniform"] / out["per_sample_coarse_monitor"]
    return out
