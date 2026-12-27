r"""Rigorous certificates for *trained* charts, by interval arithmetic.

Version 1.2 reported one number, :math:`\varepsilon^2=10^{-6}`: a worst case over
all parameters.  Here the trained parameters are certified, at three levels of
increasing scope.

==========================  ==================================================
certificate                 statement
==========================  ==================================================
:func:`grid_certificate`    :math:`\inf_{\Omega}\det J` of the chart *as
                            executed* on an ``N``-grid, in exact rational
                            arithmetic (no rounding error at all).
:func:`resolution_certificate`  one number that bounds :math:`\det J` from below
                            on **every** grid with at least ``n_min`` nodes per
                            side -- a chart trained at ``N = 64`` and deployed at
                            ``N = 1024`` is covered.
``code_box`` argument       the same, for every latent code in a box, i.e. for
                            every input of a per-sample chart.
==========================  ==================================================

Why the second one is needed.  The chart is resolution independent: the logits
are functions of the continuous coordinates, re-sampled on each grid.  A
certificate obtained on the training grid says nothing about another grid.
Theorem T6: with logits :math:`z_1,z_2` and floor :math:`\varepsilon`,

.. math::
    \det J \ge \Big[(1-\varepsilon)\frac{e^{\bar z_1(u_i)}}
                 {\operatorname{mean}_k e^{\bar z_1(u_k)}}+\varepsilon\Big]
               \Big[(1-\varepsilon)\frac{e^{z_2(u,v_j)}}
                 {\operatorname{mean}_k e^{z_2(u,v_k)}}+\varepsilon\Big]

and every quantity on the right is enclosed by interval evaluation of the
network on a partition of the square; the fraction of uniform nodes that can
fall into a partition cell is bounded for all ``N >= n_min``.

Rounding.  Each elementary operation is followed by an outward step of one unit
in the last place; matrix products use the standard
:math:`\gamma_n=n\mathrm u/(1-n\mathrm u)` bound (Higham 2002, Sec. 3.1).  The
only assumption beyond IEEE-754 is that the library ``tanh``, ``exp``, ``sin``
and ``cos`` are accurate to 4 ulp.

Scope.  :func:`grid_certificate` certifies the floating-point chart that is
executed, on one grid.  :func:`resolution_certificate` certifies the chart in
exact arithmetic for the stored parameters, on all grids; a single-precision
execution differs from it by rounding of the knots, relatively about
:math:`N\,2^{-24}`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch

from .closed_form import TriangularMap
from .monotone import DagneseTriangularChart

__all__ = ["Interval", "grid_certificate", "resolution_certificate", "ResolutionCertificate",
           "logit_enclosure"]

_U = 2.0**-53


def _down(x: np.ndarray, ulps: int = 1) -> np.ndarray:
    for _ in range(ulps):
        x = np.nextafter(x, -np.inf)
    return x


def _up(x: np.ndarray, ulps: int = 1) -> np.ndarray:
    for _ in range(ulps):
        x = np.nextafter(x, np.inf)
    return x


class Interval:
    """Array of closed intervals with outward rounding (double precision)."""

    __slots__ = ("lo", "hi")
    __array_priority__ = 100

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=np.float64)

    # -- structure -------------------------------------------------------- #
    @property
    def shape(self):
        return self.lo.shape

    def __getitem__(self, item) -> Interval:
        return Interval(self.lo[item], self.hi[item])

    @property
    def width(self) -> np.ndarray:
        return self.hi - self.lo

    @staticmethod
    def stack(items: list[Interval], axis: int = -1) -> Interval:
        shape = np.broadcast_shapes(*[i.shape for i in items])
        return Interval(np.stack([np.broadcast_to(i.lo, shape) for i in items], axis),
                        np.stack([np.broadcast_to(i.hi, shape) for i in items], axis))

    def contains(self, x) -> bool:
        x = np.asarray(x, dtype=np.float64)
        return bool(np.all(self.lo <= x) and np.all(x <= self.hi))

    # -- arithmetic ------------------------------------------------------- #
    @staticmethod
    def _coerce(x) -> Interval:
        return x if isinstance(x, Interval) else Interval(x)

    def __add__(self, other) -> Interval:
        o = self._coerce(other)
        return Interval(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other) -> Interval:
        return self + (-self._coerce(other))

    def __rsub__(self, other) -> Interval:
        return self._coerce(other) - self

    def __mul__(self, other) -> Interval:
        o = self._coerce(other)
        p = np.stack(np.broadcast_arrays(self.lo * o.lo, self.lo * o.hi,
                                         self.hi * o.lo, self.hi * o.hi))
        return Interval(_down(p.min(axis=0)), _up(p.max(axis=0)))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Interval:
        o = self._coerce(other)
        if np.any((o.lo <= 0) & (o.hi >= 0)):
            raise ZeroDivisionError("interval division by an interval containing zero")
        q = np.stack(np.broadcast_arrays(self.lo / o.lo, self.lo / o.hi,
                                         self.hi / o.lo, self.hi / o.hi))
        return Interval(_down(q.min(axis=0)), _up(q.max(axis=0)))

    def square(self) -> Interval:
        a, b = np.abs(self.lo), np.abs(self.hi)
        hi = np.maximum(a, b)
        lo = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, np.minimum(a, b))
        return Interval(np.maximum(_down(lo * lo), 0.0), _up(hi * hi))

    def intersect(self, other: Interval) -> Interval:
        return Interval(np.maximum(self.lo, other.lo), np.minimum(self.hi, other.hi))

    # -- functions -------------------------------------------------------- #
    def _monotone(self, f) -> Interval:
        return Interval(_down(f(self.lo), 4), _up(f(self.hi), 4))

    def exp(self) -> Interval:
        r = self._monotone(np.exp)
        return Interval(np.maximum(r.lo, 0.0), r.hi)

    def tanh(self) -> Interval:
        r = self._monotone(np.tanh)
        return Interval(np.maximum(r.lo, -1.0), np.minimum(r.hi, 1.0))

    def sin(self) -> Interval:
        """Range of the sine: endpoints plus every interior extremum."""
        a, b = np.sin(self.lo), np.sin(self.hi)
        lo, hi = _down(np.minimum(a, b), 4), _up(np.maximum(a, b), 4)
        # generous tests: an extremum too close to an endpoint counts as inside
        pad = 1e-9
        top = np.floor((self.hi + pad - math.pi / 2) / (2 * math.pi)) >= np.ceil(
            (self.lo - pad - math.pi / 2) / (2 * math.pi))
        bot = np.floor((self.hi + pad + math.pi / 2) / (2 * math.pi)) >= np.ceil(
            (self.lo - pad + math.pi / 2) / (2 * math.pi))
        return Interval(np.where(bot, -1.0, np.maximum(lo, -1.0)),
                        np.where(top, 1.0, np.minimum(hi, 1.0)))

    def cos(self) -> Interval:
        # pi/2 is not a double; the addition below is outward rounded by one ulp,
        # which covers the representation error of pi/2 (< 1 ulp)
        return (self + Interval(_down(math.pi / 2), _up(math.pi / 2))).sin()

    def matvec(self, weight: np.ndarray, bias: np.ndarray | None = None) -> Interval:
        """``x -> x @ W^T + b`` on the last axis, centre--radius form with a rounding bound."""
        w = np.asarray(weight, dtype=np.float64)
        mid = 0.5 * (self.lo + self.hi)
        rad = _up(np.maximum(self.hi - mid, mid - self.lo))
        c = mid @ w.T
        n = w.shape[1]
        gamma = (n + 2) * _U / (1.0 - (n + 2) * _U)
        aw = np.abs(w).T
        r = rad @ aw
        r = _up(r * (1.0 + gamma)) + _up((np.abs(mid) @ aw) * gamma * (1.0 + gamma))
        r = _up(r, 2)
        out = Interval(_down(c - r), _up(c + r))
        return out if bias is None else out + np.asarray(bias, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Enclosure of the logits
# --------------------------------------------------------------------------- #
def _pi_times(k: int) -> Interval:
    return Interval(_down(np.float64(math.pi)), _up(np.float64(math.pi))) * float(k)


def _features(u: Interval, v: Interval, n_fourier: int, code: Interval | None
              ) -> tuple[Interval, Interval, Interval]:
    """Feature vector and its derivatives in ``u`` and ``v`` (same order as the chart)."""
    one, zero = Interval(np.ones(u.shape)), Interval(np.zeros(u.shape))
    f, fu, fv = [u, v], [one, zero], [zero, one]
    for k in range(1, n_fourier + 1):
        w = _pi_times(k)
        su, cu, sv, cv = (w * u).sin(), (w * u).cos(), (w * v).sin(), (w * v).cos()
        f += [su, cu, sv, cv]
        fu += [w * cu, -(w * su), zero, zero]
        fv += [zero, zero, w * cv, -(w * sv)]
    if code is not None:
        for d in range(code.shape[-1]):
            f.append(Interval(np.full(u.shape, code.lo[d]), np.full(u.shape, code.hi[d])))
            fu.append(zero)
            fv.append(zero)
    return Interval.stack(f), Interval.stack(fu), Interval.stack(fv)


def _forward(layers, x: Interval, tangents: list[Interval]
             ) -> tuple[Interval, list[Interval]]:
    """Interval forward pass of a tanh MLP with forward-mode tangents."""
    for idx, (w, b) in enumerate(layers):
        x = x.matvec(w, b)
        tangents = [t.matvec(w) for t in tangents]
        if idx < len(layers) - 1:
            x = x.tanh()
            slope = Interval(np.ones(1)) - x.square()
            tangents = [slope * t for t in tangents]
    return x, tangents


def _mlp_layers(chart: DagneseTriangularChart, layer: int):
    if chart.activation != "tanh":
        raise NotImplementedError("the interval certificate supports tanh charts")
    return [(m.weight.detach().cpu().double().numpy(), m.bias.detach().cpu().double().numpy())
            for m in chart.nets[layer] if isinstance(m, torch.nn.Linear)]


def logit_enclosure(chart: DagneseTriangularChart, n_cells: int = 128, layer: int = 0,
                    code_box: tuple | None = None, with_slope: bool = False):
    r"""Enclosure of both logit fields on an ``n_cells x n_cells`` partition of the square.

    Returns intervals of shape ``(n_cells, n_cells, 2)``, and, if ``with_slope``, those
    of :math:`(\partial_u,\partial_v)` of the logits, ``(n_cells, n_cells, 2, 2)``.  The mean-value form
    :math:`z(B)\subset z(c)+\nabla z(B)\cdot(B-c)` is intersected with the
    natural extension; it is second-order accurate in the cell size, so the
    enclosure becomes sharp at a cost of one network evaluation per cell.
    """
    layers = _mlp_layers(chart, layer)
    code = None
    if chart.latent_dim > 0:
        if code_box is None:
            raise ValueError("this chart has a latent code: pass code_box=(lo, hi)")
        code = Interval(np.asarray(code_box[0], dtype=np.float64),
                        np.asarray(code_box[1], dtype=np.float64))
    edges = np.arange(n_cells + 1) / n_cells              # exact when n_cells is a power of two
    lo, hi = _down(edges[:-1]), _up(edges[1:])
    lo[0], hi[-1] = 0.0, 1.0
    out_lo, out_hi, sl_lo, sl_hi = [], [], [], []
    for a in range(n_cells):                              # one strip at a time: O(n_cells) memory
        u = Interval(np.full(n_cells, lo[a]), np.full(n_cells, hi[a]))
        v = Interval(lo, hi)
        natural, (zu, zv) = _forward(layers, *_split(_features(u, v, chart.n_fourier, code)))
        cu, cv = 0.5 * (u.lo + u.hi), 0.5 * (v.lo + v.hi)
        centre, _ = _forward(layers, *_split(_features(Interval(cu), Interval(cv),
                                                       chart.n_fourier, code)))
        mean_value = (centre + zu * (u - cu)[:, None] + zv * (v - cv)[:, None])
        z = natural.intersect(mean_value)
        out_lo.append(z.lo)
        out_hi.append(z.hi)
        sl_lo.append(np.stack([zu.lo, zv.lo], -1))
        sl_hi.append(np.stack([zu.hi, zv.hi], -1))
    z = Interval(np.stack(out_lo), np.stack(out_hi))
    return (z, Interval(np.stack(sl_lo), np.stack(sl_hi))) if with_slope else z


def _split(feats):
    f, fu, fv = feats
    return f, [fu, fv]


# --------------------------------------------------------------------------- #
# Certificates
# --------------------------------------------------------------------------- #
def grid_certificate(chart: DagneseTriangularChart, coords: torch.Tensor,
                     code: torch.Tensor | None = None) -> Fraction:
    r"""Exact :math:`\inf_\Omega\det J` of the chart executed on ``coords`` (rational).

    The knots are the floating-point numbers the forward pass actually uses.  For
    composed charts the product of the layer infima is returned, a lower bound.
    """
    total = Fraction(1)
    with torch.no_grad():
        for layer in range(chart.n_layers):
            g, h = chart._knots(coords, code, layer)
            g, h = g.reshape(-1, g.shape[-1]), h.reshape(-1, *h.shape[-2:])
            total *= min(TriangularMap(2 * g.double() - 1, 2 * h.double() - 1)
                         .exact_rational_det_inf(s) for s in range(g.shape[0]))
    return total


@dataclass
class ResolutionCertificate:
    """Result of :func:`resolution_certificate`."""

    det_lower_bound: float
    n_min: int
    n_cells: int
    logit_osc_row: float
    logit_osc_col: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _mean_upper(upper: np.ndarray, fall: np.ndarray, n_nodes: int, closed: bool) -> np.ndarray:
    r"""Upper bound of the average of ``f`` over ``n >= n_nodes`` uniform nodes of ``[0, 1]``.

    ``upper`` and ``fall`` bound ``f`` and :math:`(f')^-` on equal cells (last axis).
    For the half-open nodes ``k/K``, ``k < K``,

    .. math:: \frac1K\sum_{k<K} f(k/K)-\int_0^1 f = -\int_0^1 w\,f' \le \frac1K\int_0^1 (f')^-,
              \qquad 0\le w(s)=\tfrac{\lceil Ks\rceil}{K}-s\le\tfrac1K .

    With ``closed`` the nodes are ``k/(N-1)``, ``k < N``, whose average is
    :math:`\frac{N-1}{N}` of the above plus :math:`f(1)/N`.  Both bounds decrease
    in the number of nodes, hence they hold for every finer grid as well.
    """
    m = upper.shape[-1]
    slack = np.abs(upper).max(axis=-1) * (8 * m * _U) + 5e-324     # summation rounding
    mean = upper.mean(axis=-1)
    tail = _up(fall.mean(axis=-1) * (1.0 + 8 * m * _U))
    if closed:
        tail = tail + np.maximum(upper[..., -1] - mean, 0.0)
    return np.minimum(_up(mean + _up(tail / n_nodes, 2), 2) + 2 * slack, upper.max(axis=-1))


def resolution_certificate(chart: DagneseTriangularChart, n_min: int = 32, n_cells: int = 128,
                           code_box: tuple | None = None) -> ResolutionCertificate:
    r"""Lower bound of :math:`\det J` valid for **all** grids with ``N >= n_min`` (T6)."""
    if n_min < 3:
        raise ValueError("n_min must be >= 3")
    pair_radius = int(math.ceil(n_cells / (n_min - 1))) + 1
    eps = float(chart.min_increment)
    total = Interval(np.float64(1.0))
    osc_r = osc_c = 0.0
    zero = np.float64(0.0)
    for layer in range(chart.n_layers):
        z, s = logit_enclosure(chart, n_cells, layer, code_box, with_slope=True)
        z1, z2 = z[..., 0], z[..., 1]
        z1_u, z1_v, z2_v = s[..., 0, 0], s[..., 0, 1], s[..., 1, 1]

        # rows: zbar(u) = mean_v z1(u, v), one enclosure per u-cell
        zb_hi = _mean_upper(z1.hi, np.maximum(-z1_v.lo, zero), n_min, closed=True)
        zb_lo = -_mean_upper(-z1.lo, np.maximum(z1_v.hi, zero), n_min, closed=True)
        e1 = Interval(zb_hi).exp().hi
        fall1 = _up(e1 * np.maximum(-z1_u.lo.min(axis=1), zero))      # -zbar' <= max_v(-d_u z1)
        d1 = _increment_floor(zb_lo, e1, fall1, eps, n_min)

        # columns: for every u-cell, the least increment of the row h(u, .)
        e2 = Interval(z2.hi).exp().hi
        fall2 = _up(e2 * np.maximum(-z2_v.lo, zero))
        d2 = _increment_floor(z2.lo.min(axis=1), e2, fall2, eps, n_min)

        # a physical cell [u_i, u_{i+1}] pairs d1 at u_i with d2 at u_i and u_{i+1}
        d2_near = d2.copy()
        for r in range(1, min(pair_radius, n_cells - 1) + 1):
            d2_near[:-r] = np.minimum(d2_near[:-r], d2[r:])
        total = total * Interval(_down(d1 * d2_near).min())
        osc_r = max(osc_r, float(zb_hi.max() - zb_lo.min()))
        osc_c = max(osc_c, float((z2.hi.max(axis=1) - z2.lo.min(axis=1)).max()))
    return ResolutionCertificate(det_lower_bound=float(np.maximum(total.lo, 0.0)), n_min=n_min,
                                 n_cells=n_cells, logit_osc_row=osc_r, logit_osc_col=osc_c)


def _increment_floor(z_lo: np.ndarray, exp_hi: np.ndarray, fall: np.ndarray, eps: float,
                     n_min: int) -> np.ndarray:
    """Lower bound of ``K w_i = (1-eps) e^{z_i}/mean_k e^{z_k} + eps`` for ``z_i >= z_lo``.

    The softmax runs over the ``K = N - 1`` half-open nodes.
    """
    mean_hi = _mean_upper(exp_hi, fall, n_min - 1, closed=False)
    ratio = Interval(z_lo).exp() / Interval(mean_hi)
    keep = Interval(np.float64(1.0)) - Interval(np.float64(eps))
    return (keep * ratio + Interval(np.float64(eps))).lo
