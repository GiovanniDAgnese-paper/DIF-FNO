r"""Closed-form equidistributing charts: the D'Agnese chart without training.

The learned chart of version 1.2 is fitted by gradient descent on the
equidistribution loss.  That is unnecessary: the class of triangular charts
contains, for *every* positive monitor, exactly one chart that equidistributes
it, and that chart is given by two cumulative sums.

Theorem T3 (closed form).  Let :math:`\rho` be a continuous density on
:math:`[-1,1]^2` with mean one and :math:`0 < r \le \rho \le R`.  There is
exactly one triangular chart :math:`\Phi(\xi)=(g(\xi_1),h(\xi_1,\xi_2))`,
increasing in its diagonal arguments and fixing the square, with

.. math:: \rho(\Phi(\xi))\,\det J_\Phi(\xi) = 1 \quad\text{for all } \xi ,

namely the Knothe--Rosenblatt rearrangement: :math:`g` is the quantile function
of the first marginal of :math:`\rho` and :math:`h(\xi_1,\cdot)` the quantile
function of the conditional density at :math:`g(\xi_1)`.  Consequently

.. math:: 1/R \;\le\; \det J_\Phi \;\le\; 1/r .

The rearrangement is classical (Rosenblatt 1952, Knothe 1957).  What is used
here is its reading as a *mesh*: the equidistribution loss has a unique
minimiser in the chart class, the minimiser costs :math:`O(N^2)` additions, and
its Jacobian is bounded *a priori* by the bounds imposed on the density.

Theorem T4 (certificate for every input and every weight).  With
:func:`regularised_density` (blend ``beta``, cap ``cap``) the density satisfies
:math:`1-\beta \le \rho \le R_\star = \mathrm{cap}/(1-\beta)`, hence
:math:`\det J_\Phi \in [\,1/R_\star,\;1/(1-\beta)\,]` whatever field produced
the monitor -- in particular whatever a neural network predicts.  See
:func:`a_priori_det_bounds` for the version that holds for the discrete chart.

Composition.  :func:`symmetric_chart` composes a row-first chart of
:math:`\rho^\theta` with a column-first chart of the *remaining* density.  The
composition still equidistributes :math:`\rho` exactly (T3 applied twice and the
chain rule) but is genuinely two-dimensional, i.e. no longer triangular in any
fixed ordering of the axes, and it shears the mesh less.

Conventions: fields are ``(B, n1, n2)`` with ``'ij'`` indexing, coordinates live
in :math:`[-1,1]`, and all maps are piecewise bilinear on uniform reference
knots -- the same discrete class as
:class:`~dagnese_fno.geometry.monotone.DagneseTriangularChart`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import torch
import torch.nn.functional as F

__all__ = [
    "TriangularMap",
    "SymmetricMap",
    "curvature_monitor",
    "monitor_exponent",
    "regularised_density",
    "a_priori_det_bounds",
    "equidistributing_chart",
    "symmetric_chart",
    "identity_map",
    "sample_bilinear",
    "smooth_monitor",
    "interp_monotone",
]


# --------------------------------------------------------------------------- #
# Small numerical kernels
# --------------------------------------------------------------------------- #
def interp_monotone(query: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Batched piecewise-linear interpolation along the last axis.

    ``xp`` must be strictly increasing; ``query`` is clamped to its range.
    """
    xp = xp.contiguous()
    i = torch.searchsorted(xp, query.contiguous()).clamp(1, xp.shape[-1] - 1)
    x0, x1 = xp.gather(-1, i - 1), xp.gather(-1, i)
    f0, f1 = fp.gather(-1, i - 1), fp.gather(-1, i)
    t = ((query - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return f0 + (f1 - f0) * t


def _cdf(density: torch.Tensor) -> torch.Tensor:
    """Trapezoidal cumulative distribution on a uniform grid, normalised to ``[0, 1]``."""
    inc = 0.5 * (density[..., 1:] + density[..., :-1])
    c = torch.cat([torch.zeros_like(inc[..., :1]), torch.cumsum(inc, dim=-1)], dim=-1)
    return c / c[..., -1:]


def _trapz_mean(field: torch.Tensor, dim: int) -> torch.Tensor:
    """Mean over a uniform grid with trapezoidal weights (keeps the axis)."""
    n = field.shape[dim]
    w = torch.ones(n, dtype=field.dtype, device=field.device)
    w[0] = w[-1] = 0.5
    shape = [1] * field.dim()
    shape[dim] = n
    return (field * w.view(shape)).sum(dim=dim, keepdim=True) / (n - 1)


def sample_bilinear(field: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Bilinear interpolation of a nodal field at reference points ``(s, t)``.

    ``field`` is ``(B, n1, n2)`` or ``(B, C, n1, n2)``; ``s, t`` are ``(B, ...)``
    in :math:`[-1,1]`, ``s`` along tensor axis ``n1``.
    """
    squeeze = field.dim() == 3
    f = field.unsqueeze(1) if squeeze else field
    b = f.shape[0]
    grid = torch.stack([t, s], dim=-1).reshape(b, -1, 1, 2)
    out = F.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out = out.reshape(b, f.shape[1], *s.shape[1:])
    return out.squeeze(1) if squeeze else out


def _uniform(n: int, like: torch.Tensor) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, n, dtype=like.dtype, device=like.device)


# --------------------------------------------------------------------------- #
# The chart
# --------------------------------------------------------------------------- #
@dataclass
class TriangularMap:
    """Piecewise-bilinear triangular chart given by its knots.

    ``g`` is ``(B, n1)`` and ``h`` is ``(B, n1, n2)``; both are strictly
    increasing along their last axis and run from ``-1`` to ``1``.
    """

    g: torch.Tensor
    h: torch.Tensor

    # -- evaluation ------------------------------------------------------- #
    @property
    def shape(self) -> tuple[int, int]:
        return self.h.shape[-2], self.h.shape[-1]

    def nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Physical coordinates of the reference nodes, two ``(B, n1, n2)`` arrays."""
        return self.g.unsqueeze(-1).expand_as(self.h), self.h

    def evaluate(self, s: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Image of arbitrary reference points ``(B, ...)``."""
        b, n1 = self.g.shape
        knots = _uniform(n1, self.g).expand(b, n1)
        x1 = interp_monotone(s.reshape(b, -1), knots, self.g).reshape(s.shape)
        return x1, sample_bilinear(self.h, s, t)

    def inverse_tensor(self, x1: torch.Tensor, x2: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference coordinates of the tensor grid ``x1 x x2`` -- ``(B, P1, P2)`` each."""
        b, n1 = self.g.shape
        n2 = self.h.shape[-1]
        p1, p2 = x1.shape[0], x2.shape[0]
        s = interp_monotone(x1.expand(b, p1), self.g, _uniform(n1, self.g).expand(b, n1))
        rows = self._rows(s)                                        # (B, P1, n2)
        t = interp_monotone(x2.expand(b, p1, p2), rows, _uniform(n2, self.g).expand(b, p1, n2))
        return s.unsqueeze(-1).expand(b, p1, p2), t

    def inverse(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form inverse at arbitrary points ``(B, ...)`` (two bracketed searches)."""
        b, n1 = self.g.shape
        n2 = self.h.shape[-1]
        a, c = x1.reshape(b, -1), x2.reshape(b, -1)
        s = interp_monotone(a, self.g, _uniform(n1, self.g).expand(b, n1))
        pos = (s + 1.0) * 0.5 * (n1 - 1)
        i = pos.floor().long().clamp(0, n1 - 2)
        w = pos - i.to(pos.dtype)
        flat = self.h.reshape(b, -1)

        def knot(j: torch.Tensor) -> torch.Tensor:
            return flat.gather(1, i * n2 + j) * (1 - w) + flat.gather(1, (i + 1) * n2 + j) * w

        lo, hi = torch.zeros_like(i), torch.full_like(i, n2 - 1)
        for _ in range(int(math.ceil(math.log2(n2))) + 1):
            mid = (lo + hi) // 2
            below = knot(mid) <= c
            lo = torch.where(below, mid, lo)
            hi = torch.maximum(torch.where(below, hi, mid), lo + 1)
        lo = lo.clamp(0, n2 - 2)
        k0, k1 = knot(lo), knot(lo + 1)
        t = (lo.to(s.dtype) + ((c - k0) / (k1 - k0)).clamp(0.0, 1.0)) / (n2 - 1) * 2.0 - 1.0
        return s.reshape(x1.shape), t.reshape(x1.shape)

    def _rows(self, s: torch.Tensor) -> torch.Tensor:
        b, n1, n2 = self.h.shape
        pos = (s + 1.0) * 0.5 * (n1 - 1)
        i = pos.floor().long().clamp(0, n1 - 2)
        w = (pos - i.to(pos.dtype)).unsqueeze(-1)
        idx = i.unsqueeze(-1).expand(b, s.shape[1], n2)
        return self.h.gather(1, idx) * (1 - w) + self.h.gather(1, idx + 1) * w

    # -- Jacobian --------------------------------------------------------- #
    def det_extrema(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Exact ``(inf, sup)`` of :math:`\det J` over the closed square, per sample.

        On a cell :math:`\det J=\frac{4}{\Delta\xi_1\Delta\xi_2}\Delta g_i
        [(1-\tau)\Delta_v h_{ij}+\tau\Delta_v h_{i+1,j}]` is affine in
        :math:`\tau`, so its extrema over the cell sit on the two edges: the
        infimum over the *continuum* is a finite minimum, not a bound.
        """
        n1, n2 = self.shape
        dg = torch.diff(self.g, dim=-1).unsqueeze(-1) * (n1 - 1) / 2.0
        dh = torch.diff(self.h, dim=-1) * (n2 - 1) / 2.0
        lo = dg * torch.minimum(dh[:, :-1], dh[:, 1:])
        hi = dg * torch.maximum(dh[:, :-1], dh[:, 1:])
        return lo.amin(dim=(-2, -1)), hi.amax(dim=(-2, -1))

    def nodal_det(self) -> torch.Tensor:
        """Positive nodal determinant: product of central (positive) increments."""
        n1, n2 = self.shape
        dg = _central(self.g) * (n1 - 1) / 2.0
        dh = _central(self.h) * (n2 - 1) / 2.0
        return dg.unsqueeze(-1) * dh

    def exact_rational_det_inf(self, sample: int = 0) -> Fraction:
        """The infimum of ``det J`` in *exact rational arithmetic*.

        Floating-point knots are dyadic rationals, so the piecewise-bilinear map
        they define has a rational infimum that can be computed with zero
        rounding error.  This certifies the map that is actually executed, not
        an idealisation of it.
        """
        n1, n2 = self.shape
        g = self.g[sample].detach().cpu().double().tolist()
        h = self.h[sample].detach().cpu().double().tolist()
        dg = [Fraction(g[i + 1]) - Fraction(g[i]) for i in range(n1 - 1)]
        dh = [min(Fraction(r[j + 1]) - Fraction(r[j]) for j in range(n2 - 1)) for r in h]
        scale = Fraction((n1 - 1) * (n2 - 1), 4)
        return scale * min(dg[i] * min(dh[i], dh[i + 1]) for i in range(n1 - 1))


def _central(x: torch.Tensor) -> torch.Tensor:
    """Central differences (one-sided at the ends): a sum of positive increments."""
    d = torch.diff(x, dim=-1)
    return torch.cat([d[..., :1], 0.5 * (d[..., 1:] + d[..., :-1]), d[..., -1:]], dim=-1)


@dataclass
class SymmetricMap:
    """``outer o inner`` with ``inner`` triangular in the *swapped* axes.

    ``inner.g`` moves the second coordinate, ``inner.h`` the first; the
    composition is injective and orientation preserving because both factors
    are, and it is not triangular in either ordering.
    """

    outer: TriangularMap
    inner: TriangularMap

    @property
    def shape(self) -> tuple[int, int]:
        n2, n1 = self.inner.shape
        return n1, n2

    def nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        t, s = self.inner.nodes()                                   # indexed (eta2, eta1)
        return self.outer.evaluate(s.transpose(-1, -2), t.transpose(-1, -2))

    def evaluate(self, s: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, a = self.inner.evaluate(t, s)
        return self.outer.evaluate(a, b)

    def inverse(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.outer.inverse(x1, x2)
        t, s = self.inner.inverse(b, a)
        return s, t

    def inverse_tensor(self, x1: torch.Tensor, x2: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.outer.inverse_tensor(x1, x2)
        t, s = self.inner.inverse(b.contiguous(), a.contiguous())
        return s, t

    def det_extrema(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Rigorous (not exact) bounds: products of the extrema of the factors."""
        lo1, hi1 = self.outer.det_extrema()
        lo2, hi2 = self.inner.det_extrema()
        return lo1 * lo2, hi1 * hi2

    def nodal_det(self) -> torch.Tensor:
        t, s = self.inner.nodes()
        d2 = self.inner.nodal_det().transpose(-1, -2)
        d1 = sample_bilinear(self.outer.nodal_det(), s.transpose(-1, -2), t.transpose(-1, -2))
        return d1 * d2

    def exact_rational_det_inf(self, sample: int = 0) -> Fraction:
        """Exact rational *lower bound* (product of the exact infima of the factors)."""
        return (self.outer.exact_rational_det_inf(sample)
                * self.inner.exact_rational_det_inf(sample))


def identity_map(batch: int, shape: tuple[int, int], like: torch.Tensor) -> TriangularMap:
    n1, n2 = shape
    return TriangularMap(_uniform(n1, like).expand(batch, n1),
                         _uniform(n2, like).expand(batch, n1, n2))


# --------------------------------------------------------------------------- #
# Monitors
# --------------------------------------------------------------------------- #
def monitor_exponent(p: float, d: int) -> float:
    r"""Exponent :math:`q=dp/(2p+d)` of the :math:`L^p`-optimal curvature monitor.

    For piecewise-linear interpolation in dimension ``d`` the mesh density that
    minimises the leading term of the :math:`L^p` error is
    :math:`\rho\propto|D^2u|^{q}` (T1; :math:`2/5` in 1-D and :math:`2/3` in 2-D
    for :math:`p=2`).  ``p = inf`` gives :math:`d/2`.
    """
    if math.isinf(p):
        return d / 2.0
    return d * p / (2.0 * p + d)


def smooth_monitor(m: torch.Tensor, passes: int, axes: tuple[int, ...] = (-2, -1)) -> torch.Tensor:
    """``passes`` sweeps of the positive ``[1/4, 1/2, 1/4]`` filter along ``axes``."""
    for _ in range(int(passes)):
        for ax in axes:
            n = m.shape[ax]
            first, last = m.narrow(ax, 0, 1), m.narrow(ax, n - 1, 1)
            x = torch.cat([first, m, last], dim=ax)
            m = 0.25 * x.narrow(ax, 0, n) + 0.5 * x.narrow(ax, 1, n) + 0.25 * x.narrow(ax, 2, n)
    return m


def curvature_monitor(u: torch.Tensor, spacing: tuple[float, float], mode: str = "full",
                      p: float = 2.0, smooth: int = 1) -> torch.Tensor:
    r"""The :math:`L^p`-optimal monitor :math:`|D^2u|^{q}` on a uniform grid.

    ``mode="slice"`` uses :math:`|\partial_{22}u|` only (one-dimensional
    adaptation of the second coordinate, independently on every row);
    ``mode="full"`` uses the Frobenius norm of the Hessian.
    """
    if u.dim() != 3:
        raise ValueError(f"u must be (B, n1, n2), got {tuple(u.shape)}")
    h1, h2 = spacing
    x = F.pad(u.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    c = x[:, 1:-1, 1:-1]
    u22 = (x[:, 1:-1, 2:] - 2 * c + x[:, 1:-1, :-2]) / h2**2
    u22 = torch.cat([u22[..., 1:2], u22[..., 1:-1], u22[..., -2:-1]], dim=-1)
    if mode == "slice":
        curv = u22.abs()
        return smooth_monitor(curv ** monitor_exponent(p, 1), smooth, axes=(-1,))
    if mode != "full":
        raise ValueError(f"unknown mode {mode!r}")
    u11 = (x[:, 2:, 1:-1] - 2 * c + x[:, :-2, 1:-1]) / h1**2
    u11 = torch.cat([u11[:, 1:2], u11[:, 1:-1], u11[:, -2:-1]], dim=-2)
    u12 = (x[:, 2:, 2:] - x[:, 2:, :-2] - x[:, :-2, 2:] + x[:, :-2, :-2]) / (4 * h1 * h2)
    curv = (u11**2 + 2 * u12**2 + u22**2).sqrt()
    return smooth_monitor(curv ** monitor_exponent(p, 2), smooth)


def regularised_density(monitor: torch.Tensor, beta: float = 0.8, cap: float | None = 30.0,
                        mode: str = "full") -> torch.Tensor:
    r"""Mean-one density :math:`\min\{(1-\beta)+\beta m/\bar m,\;\mathrm{cap}\}/c`.

    The blend keeps a fraction :math:`1-\beta` of the nodes uniformly spread (it
    is what makes the safety bound T5 hold), the cap limits compression, and
    :math:`c\in[1-\beta,1]` renormalises the mean.  A vanishing monitor gives the
    uniform density, i.e. the identity chart.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    if cap is not None and cap < 1.0:
        raise ValueError("cap must be >= 1")
    dims = (-1,) if mode == "slice" else (-2, -1)

    def mean(x: torch.Tensor) -> torch.Tensor:
        for ax in dims:
            x = _trapz_mean(x, ax)
        return x

    m = torch.nan_to_num(monitor, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    # divide by the maximum first: a huge monitor must not overflow the mean
    peak = m.amax(dim=dims, keepdim=True)
    m = torch.where(peak > 0, m / peak.clamp_min(torch.finfo(m.dtype).tiny), torch.ones_like(m))
    rho = (1.0 - beta) + beta * m / mean(m)
    if cap is not None:
        rho = rho.clamp_max(float(cap))
    return rho / mean(rho)


def a_priori_det_bounds(beta: float, cap: float, mode: str = "slice") -> tuple[float, float]:
    r"""T4: bounds of :math:`\det J` valid for every input and every set of weights.

    With :math:`r=1-\beta` and :math:`R=\mathrm{cap}/(1-\beta)` the continuum chart
    satisfies :math:`1/R\le\det J\le 1/r`.  The *discrete* one-dimensional chart
    (``mode="slice"``) satisfies the same bounds exactly.  The discrete
    two-dimensional chart pairs a row spacing averaged over a cell with a
    conditional density taken at its edges, and what holds for it on every grid
    is the weaker :math:`[\,r/R^2,\;R/r^2\,]` (``mode="full"``); the excess over the
    continuum bounds vanishes linearly with the mesh size.
    """
    r, big = 1.0 - beta, float(cap) / (1.0 - beta)
    if mode == "slice":
        return 1.0 / big, 1.0 / r
    if mode != "full":
        raise ValueError(f"unknown mode {mode!r}")
    return r / big**2, big / r**2


# --------------------------------------------------------------------------- #
# Closed-form charts
# --------------------------------------------------------------------------- #
def equidistributing_chart(density: torch.Tensor, shape: tuple[int, int] | None = None,
                           mode: str = "full") -> TriangularMap:
    r"""The unique triangular chart that equidistributes ``density`` (T3).

    Parameters
    ----------
    density:
        ``(B, m1, m2)`` positive nodal values on the uniform physical grid; read
        as a piecewise-linear function.
    shape:
        Knots ``(n1, n2)`` of the returned chart (default: the grid of the density).
    mode:
        ``"full"`` -- two-dimensional rearrangement;
        ``"slice"`` -- :math:`\Phi(\xi)=(\xi_1,h(\xi_1,\xi_2))`, i.e. a
        one-dimensional moving mesh in the second coordinate for every value of
        the first (a space-time problem with ``xi_1 = t``).

    Cost: cumulative sums and one bracketed search per knot; no parameters, no
    iteration.
    """
    if density.dim() != 3:
        raise ValueError(f"density must be (B, m1, m2), got {tuple(density.shape)}")
    b, m1, m2 = density.shape
    n1, n2 = shape if shape is not None else (m1, m2)
    x1, x2 = _uniform(m1, density), _uniform(m2, density)
    q1 = torch.linspace(0.0, 1.0, n1, dtype=density.dtype, device=density.device)
    q2 = torch.linspace(0.0, 1.0, n2, dtype=density.dtype, device=density.device)

    if mode == "slice":
        g = _uniform(n1, density).expand(b, n1)
    elif mode == "full":
        marginal = _trapz_mean(density, -1).squeeze(-1)
        g = interp_monotone(q1.expand(b, n1), _cdf(marginal), x1.expand(b, m1))
        g = _pin(g)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    pos = (g + 1.0) * 0.5 * (m1 - 1)
    i = pos.floor().long().clamp(0, m1 - 2)
    w = (pos - i.to(pos.dtype)).unsqueeze(-1)
    idx = i.unsqueeze(-1).expand(b, n1, m2)
    rows = density.gather(1, idx) * (1 - w) + density.gather(1, idx + 1) * w
    h = interp_monotone(q2.expand(b, n1, n2), _cdf(rows), x2.expand(b, n1, m2))
    return TriangularMap(g, _pin(h))


def _pin(k: torch.Tensor) -> torch.Tensor:
    """Fix the end knots to exactly ``-1`` and ``1`` (they are, up to round-off)."""
    one = torch.ones_like(k[..., :1])
    return torch.cat([-one, k[..., 1:-1], one], dim=-1)


def symmetric_chart(density: torch.Tensor, shape: tuple[int, int] | None = None,
                    theta: float = 0.5) -> SymmetricMap:
    r"""Two-dimensional equidistributing chart by composition.

    ``outer`` is the row-first chart of :math:`\rho^\theta` (normalised) and
    ``inner`` the column-first chart of the remaining density
    :math:`\rho(\Phi_1)\det J_{\Phi_1}`.  By the chain rule
    :math:`\rho(\Phi_1\circ\Phi_2)\det J_{\Phi_1\circ\Phi_2}=1` for **every**
    :math:`\theta\in[0,1]`; ``theta = 1`` is the row-first chart alone.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1]")
    b, m1, m2 = density.shape
    n1, n2 = shape if shape is not None else (m1, m2)
    part = density ** float(theta)
    part = part / _trapz_mean(_trapz_mean(part, -1), -2)
    outer = equidistributing_chart(part, (m1, m2))
    y1, y2 = outer.nodes()
    # det J of the outer chart at its nodes is 1/part(Phi_1) by T3
    remaining = sample_bilinear(density, y1, y2) / sample_bilinear(part, y1, y2)
    remaining = remaining / _trapz_mean(_trapz_mean(remaining, -1), -2)
    inner = equidistributing_chart(remaining.transpose(-1, -2), (n2, n1))
    return SymmetricMap(outer, inner)
