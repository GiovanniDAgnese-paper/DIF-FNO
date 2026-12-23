r"""Geo-FNO baseline: a deformation *learned end to end* (Li et al., arXiv:2207.05209).

A compact re-implementation of the published architecture, not the authors'
code.  A network :math:`\psi:x\mapsto\xi=x+\delta(x,c(a))` maps physical to
computational coordinates; the first spectral layer reads the input at scattered
points through a non-uniform DFT in :math:`\xi`, the interior layers are an
ordinary FNO on a latent uniform grid, and the last one evaluates its Fourier
series at :math:`\psi(x)` for arbitrary query points :math:`x`:

.. math::
    \hat v(k)=\tfrac1M\sum_m v(x_m)e^{-i\pi k\cdot\psi(x_m)},\qquad
    w(x)=\sum_k R(k)\hat v(k)\,e^{i\pi k\cdot\psi(x)}.

Differences from the closed-form chart that matter here: the deformation has
parameters and a training signal of its own, nothing prevents it from folding
(:meth:`GeoFNO2d.folding` measures it), and the decoder is *nonlinear* in space
-- it is not subject to the floor of Theorem T2, which makes it a strong
baseline for solutions with sharp features.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.closed_form import sample_bilinear
from .spectral import TruncatedSpectralConv2d

__all__ = ["GeoFNO2d"]


def _phases(xi: torch.Tensor, modes: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """``exp(i pi k xi)`` factors, ``(B, M, 2 m1)`` and ``(B, M, m2)``."""
    m1, m2 = modes
    k1 = torch.cat([torch.arange(m1), torch.arange(-m1, 0)]).to(xi)
    k2 = torch.arange(m2).to(xi)
    a, b = math.pi * xi[..., :1] * k1, math.pi * xi[..., 1:] * k2
    return torch.complex(a.cos(), a.sin()), torch.complex(b.cos(), b.sin())


class _Deformation(nn.Module):
    """:math:`x\\mapsto x+\\delta(x,c)` with sinusoidal features, identity at initialisation."""

    def __init__(self, latent: int, hidden: int = 32, octaves: int = 4) -> None:
        super().__init__()
        self.octaves = octaves
        self.net = nn.Sequential(nn.Linear(2 + 4 * octaves + latent, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        f = [x]
        for j in range(self.octaves):
            f += [torch.sin(math.pi * 2**j * x), torch.cos(math.pi * 2**j * x)]
        f.append(code.unsqueeze(1).expand(-1, x.shape[1], -1))
        return x + self.net(torch.cat(f, dim=-1))


class GeoFNO2d(nn.Module):
    """Geo-FNO on fields given on a tensor grid, evaluated at arbitrary points."""

    def __init__(self, in_fields: int = 1, nodes: tuple[int, int] = (16, 64),
                 latent_grid: tuple[int, int] = (20, 64), width: int = 20,
                 modes: tuple[int, int] = (6, 16), n_layers: int = 8, head: int = 64,
                 code_dim: int = 16, masked: bool = False) -> None:
        super().__init__()
        if n_layers < 2:
            raise ValueError("Geo-FNO needs at least an input and an output spectral layer")
        self.in_fields, self.nodes, self.latent_grid = int(in_fields), tuple(nodes), latent_grid
        self.modes, self.width, self.masked = tuple(modes), int(width), bool(masked)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_fields, 16, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 16)), nn.Flatten(), nn.Linear(16 * 128, 64), nn.GELU(),
            nn.Linear(64, code_dim))
        self.deform = _Deformation(code_dim)
        self.lift = nn.Linear(2 + in_fields, width)
        scale = 0.5 / width
        shape = (2 * modes[0] * modes[1], width, width)
        self._dft: dict = {}
        self.r_in = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.r_out = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.spectral = nn.ModuleList(
            TruncatedSpectralConv2d(width, width, *modes) for _ in range(n_layers - 2))
        self.local = nn.ModuleList(nn.Linear(width, width) for _ in range(n_layers - 2))
        self.grid_in = nn.Linear(2, width)
        self.point_out = nn.Linear(2, width)
        self.head = nn.Sequential(nn.Linear(width, head), nn.GELU(), nn.Linear(head, 1))

    def _multiply(self, v: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        b, c, k1, k2 = v.shape
        y = torch.bmm(v.permute(2, 3, 0, 1).reshape(k1 * k2, b, c), weight)
        return y.reshape(k1, k2, b, c).permute(2, 3, 0, 1)

    def _evaluate(self, coeff: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Real Fourier series at points ``xi``: ``(B, C, K1, m2)`` -> ``(B, M, C)``."""
        e1, e2 = _phases(xi, self.modes)
        b, c, k1, k2 = coeff.shape
        y = torch.bmm(e1, coeff.permute(0, 2, 1, 3).reshape(b, k1, c * k2))
        y = torch.view_as_real(y).reshape(b, -1, c, k2, 2)
        mult = torch.full((k2, 1), 2.0, dtype=xi.dtype, device=xi.device)
        mult[0] = 1.0
        ph = torch.view_as_real(e2.conj().resolve_conj()) * mult    # Re(yz) = <y, conj z>
        return torch.einsum("bmckr,bmkr->bmc", y, ph)

    def _latent_dft(self, like: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """DFT matrices of the uniform latent grid (nodes ``-1 + 2j/n``)."""
        key = (like.dtype, like.device)
        if key not in self._dft:
            n1, n2 = self.latent_grid
            g1 = (2 * torch.arange(n1) / n1 - 1.0).to(like)
            g2 = (2 * torch.arange(n2) / n2 - 1.0).to(like)
            e1 = _phases(torch.stack([g1, g1], -1)[None], self.modes)[0][0]
            e2 = _phases(torch.stack([g2, g2], -1)[None], self.modes)[1][0]
            mult = torch.full((self.modes[1],), 2.0).to(like)
            mult[0] = 1.0
            grid = torch.stack(torch.meshgrid(g1, g2, indexing="ij"), -1)
            self._dft[key] = (e1, (e2 * mult).T.contiguous(), e1.conj().T.resolve_conj() / n1,
                              e2.conj().resolve_conj() / n2, grid)
        return self._dft[key]

    def encode(self, fields: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fourier coefficients of the last hidden layer and the code of the deformation."""
        b = fields.shape[0]
        s, t = torch.meshgrid(torch.linspace(-1, 1, self.nodes[0]).to(fields),
                              torch.linspace(-1, 1, self.nodes[1]).to(fields), indexing="ij")
        a = sample_bilinear(fields, s.expand(b, *s.shape), t.expand(b, *t.shape))
        code = self.encoder(a)
        x = torch.stack([s, t], -1).reshape(1, -1, 2).expand(b, -1, 2)
        v = self.lift(torch.cat([x, a.flatten(2).transpose(1, 2)], -1))        # (B, M, C)
        e1, e2 = _phases(self.deform(x, code), self.modes)
        m, c, k2 = v.shape[1], self.width, self.modes[1]
        left = torch.einsum("bmc,bmkr->bmckr", v, torch.view_as_real(e2.conj().resolve_conj()))
        left = torch.view_as_complex(left.contiguous()).reshape(b, m, c * k2)
        vh = torch.bmm(e1.conj().transpose(1, 2), left).reshape(b, -1, c, k2)
        vh = vh.transpose(1, 2) / m
        inv1, inv2, fwd1, fwd2, g = self._latent_dft(fields)
        w = (inv1 @ self._multiply(vh, self.r_in) @ inv2).real.permute(0, 2, 3, 1)
        w = F.gelu(w + self.grid_in(g))
        for spec, loc in zip(self.spectral, self.local):
            w = F.gelu(spec(w.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) + loc(w))
        wh = fwd1 @ (w.permute(0, 3, 1, 2).to(fwd2.dtype) @ fwd2)
        return self._multiply(wh, self.r_out), code

    def decode(self, coeff: torch.Tensor, code: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Prediction at physical points ``x`` ``(B, M, 2)`` -> ``(B, M)``."""
        w = self._evaluate(coeff, self.deform(x, code)) + self.point_out(x)
        return self.head(F.gelu(w)).squeeze(-1)

    def forward(self, fields: torch.Tensor, points: torch.Tensor | None = None,
                chunk: int = 4096) -> tuple[torch.Tensor, dict]:
        """Prediction at ``points``, or on the grid of ``fields`` if ``points`` is ``None``."""
        b, _, p1, p2 = fields.shape
        coeff, code = self.encode(fields)
        full = points is None
        if full:
            s, t = torch.meshgrid(torch.linspace(-1, 1, p1).to(fields),
                                  torch.linspace(-1, 1, p2).to(fields), indexing="ij")
            points = torch.stack([s, t], -1).reshape(1, -1, 2).expand(b, -1, 2)
        u = torch.cat([self.decode(coeff, code, x) for x in points.split(chunk, dim=1)], 1)
        if self.masked:
            level = sample_bilinear(fields[:, 0], points[..., 0], points[..., 1])
            u = u * (level > 0).to(u.dtype)
        return (u.reshape(b, p1, p2) if full else u), {"chart": None}

    @torch.no_grad()
    def folding(self, fields: torch.Tensor, n: int = 65) -> torch.Tensor:
        """Fraction of cells of an ``n x n`` grid on which the learned map folds, per sample."""
        b = fields.shape[0]
        s, t = torch.meshgrid(torch.linspace(-1, 1, self.nodes[0]).to(fields),
                              torch.linspace(-1, 1, self.nodes[1]).to(fields), indexing="ij")
        code = self.encoder(sample_bilinear(fields, s.expand(b, *s.shape), t.expand(b, *t.shape)))
        g = torch.linspace(-1, 1, n).to(fields)
        x = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1)
        xi = self.deform(x.reshape(1, -1, 2).expand(b, -1, 2), code).reshape(b, n, n, 2)
        d1, d2 = xi[:, 1:] - xi[:, :-1], xi[:, :, 1:] - xi[:, :, :-1]
        det = d1[:, :, :-1, 0] * d2[:, :-1, :, 1] - d1[:, :, :-1, 1] * d2[:, :-1, :, 0]
        return (det <= 0).double().mean(dim=(1, 2))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
