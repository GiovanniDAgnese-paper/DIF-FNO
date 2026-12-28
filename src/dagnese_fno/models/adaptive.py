r"""Adaptive Chart Operator: predict, re-mesh in closed form, predict again.

.. math::
    v_0 = \mathcal G_1(a)\ \text{on the uniform grid},\qquad
    \Phi = \mathrm{KR}\big[\rho(|D^2 v_0|)\big],\qquad
    u = \mathcal P_\Phi^{-1}\Big(\mathcal P_\Phi v_0
        + \mathcal G_2\big(\Phi,\ \mathcal P_\Phi a,\ \mathcal P_\Phi v_0,\ \log\det J_\Phi\big)\Big).

The chart is **not learned**.  It is the closed-form Knothe--Rosenblatt chart of
Theorem T3, evaluated on the monitor of the operator's own first prediction, so

* every input gets its own mesh, at the cost of a few cumulative sums and with
  no additional parameters;
* the mesh cannot fold, whatever the network predicts (T4), including for
  untrained weights and out-of-distribution inputs;
* no equidistribution loss, barrier or penalty is needed.

The ablation arms share parameters, initialisation and data order and differ in
one line -- which mesh the second stage sees:

``uniform``    the reference grid;
``shared``     one fixed mesh for all inputs, the optimal shared mesh of T1
               computed from the training targets;
``sample``     the mesh of this input, row-first chart;
``symmetric``  the mesh of this input, symmetric composition of two charts.

``stages=1`` is a plain FNO on the uniform grid.

Decoder.  With ``decoder="linear"`` the last stage outputs nodal values which are
interpolated: the operator then takes values in a linear space fixed by the mesh
and obeys the floor of Theorem T2.  With ``decoder="nonlinear"`` the *hidden
features* are interpolated and the head acts at every query point,

.. math:: u(x) = (\mathcal P_\Phi v_0)(\Phi^{-1}x)
          + \mathrm{head}\big(w(\Phi^{-1}x)\big),

which has exactly the same parameters but is not a linear reconstruction, so no
such floor applies.  Mesh and decoder are the two ways around T2; the ablation
crosses them.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.closed_form import (
    SymmetricMap,
    TriangularMap,
    curvature_monitor,
    equidistributing_chart,
    identity_map,
    regularised_density,
    sample_bilinear,
    symmetric_chart,
)
from .spectral import TruncatedSpectralConv2d

__all__ = ["AdaptiveChartOperator", "FourierBackbone", "MESHES"]

MESHES = ("uniform", "shared", "sample", "symmetric")
DECODERS = ("linear", "nonlinear")


class FourierBackbone(nn.Module):
    """FNO on ``(B, N1, N2, C)`` with zero padding of the non-periodic axes."""

    def __init__(self, in_channels: int, width: int = 20, modes: tuple[int, int] = (6, 16),
                 n_layers: int = 4, head: int = 64, padding: tuple[int, int] = (4, 0)) -> None:
        super().__init__()
        self.padding = (int(padding[0]), int(padding[1]))
        self.lift = nn.Linear(in_channels, width)
        self.spectral = nn.ModuleList(
            TruncatedSpectralConv2d(width, width, *modes) for _ in range(n_layers))
        self.local = nn.ModuleList(nn.Linear(width, width) for _ in range(n_layers))
        self.head = nn.Sequential(nn.Linear(width, head), nn.GELU(), nn.Linear(head, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Last hidden layer, ``(B, N1, N2, width)``."""
        n1, n2 = x.shape[1:3]
        x = self.lift(x)
        x = F.pad(x, (0, 0, 0, self.padding[1], 0, self.padding[0]))
        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            x = spec(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) + loc(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        return x[:, :n1, :n2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


class AdaptiveChartOperator(nn.Module):
    r"""Two-stage operator on a per-sample closed-form mesh.

    Parameters
    ----------
    in_fields:
        Number of input fields given on the physical evaluation grid.
    grid:
        Computational grid ``(N1, N2)`` of both stages.
    mesh:
        One of :data:`MESHES`.
    chart_mode:
        ``"full"`` moves nodes in both directions; ``"slice"`` only in the second
        coordinate, independently for every value of the first (space--time).
    beta, cap:
        Safety blend and compression cap of the density (T4, T5).
    masked:
        If true, the *first* input field is a level set whose positive part is the
        domain, and every output is multiplied by its indicator.
    decoder:
        ``"linear"`` interpolates nodal outputs, ``"nonlinear"`` interpolates the
        last hidden layer and applies the head at the query points.
    """

    def __init__(self, in_fields: int = 1, grid: tuple[int, int] = (16, 64), stages: int = 2,
                 mesh: str = "sample", chart_mode: str = "slice", width: int = 20,
                 modes: tuple[int, int] = (6, 16), n_layers: int = 4,
                 padding: tuple[int, int] = (4, 0), beta: float = 0.8, cap: float = 30.0,
                 smooth: int = 1, theta: float = 0.5, masked: bool = False,
                 decoder: str = "linear") -> None:
        super().__init__()
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}, got {decoder!r}")
        if mesh not in MESHES:
            raise ValueError(f"mesh must be one of {MESHES}, got {mesh!r}")
        if stages not in (1, 2):
            raise ValueError("stages must be 1 or 2")
        if chart_mode not in ("full", "slice"):
            raise ValueError("chart_mode must be 'full' or 'slice'")
        if mesh == "symmetric" and chart_mode == "slice":
            raise ValueError("the symmetric chart moves both coordinates: use chart_mode='full'")
        self.in_fields, self.grid, self.stages = int(in_fields), tuple(grid), int(stages)
        self.mesh, self.chart_mode = mesh, chart_mode
        self.beta, self.cap, self.smooth, self.theta = beta, cap, int(smooth), theta
        self.masked, self.decoder = bool(masked), decoder
        self.first = FourierBackbone(2 + in_fields, width, modes, n_layers, padding=padding)
        self.second = (FourierBackbone(4 + in_fields, width, modes, n_layers, padding=padding)
                       if stages == 2 else None)
        n1, n2 = self.grid
        self.register_buffer("shared_g", torch.linspace(-1, 1, n1)[None])
        self.register_buffer("shared_h", torch.linspace(-1, 1, n2).expand(1, n1, n2).clone())

    # ------------------------------------------------------------------ #
    def set_shared_mesh(self, chart: TriangularMap) -> None:
        """Install the mesh used by ``mesh="shared"`` (first sample of ``chart``)."""
        self.shared_g.copy_(chart.g[:1].to(self.shared_g))
        self.shared_h.copy_(chart.h[:1].to(self.shared_h))

    @torch.no_grad()
    def chart_from(self, v: torch.Tensor) -> TriangularMap | SymmetricMap:
        """Closed-form chart of the monitor of a nodal field on the uniform grid."""
        n1, n2 = v.shape[-2:]
        m = curvature_monitor(v.detach(), (2.0 / (n1 - 1), 2.0 / (n2 - 1)),
                              mode=self.chart_mode, smooth=self.smooth)
        rho = regularised_density(m, beta=self.beta, cap=self.cap, mode=self.chart_mode)
        if self.mesh == "symmetric":
            return symmetric_chart(rho, self.grid, theta=self.theta)
        return equidistributing_chart(rho, self.grid, mode=self.chart_mode)

    def _chart(self, v0: torch.Tensor) -> TriangularMap | SymmetricMap:
        b = v0.shape[0]
        if self.mesh == "uniform":
            return identity_map(b, self.grid, v0)
        if self.mesh == "shared":
            return TriangularMap(self.shared_g.expand(b, -1), self.shared_h.expand(b, -1, -1))
        return self.chart_from(v0)

    @staticmethod
    def _tensor_grid(b: int, x1: torch.Tensor, x2: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor]:
        s, t = torch.meshgrid(x1, x2, indexing="ij")
        return s.expand(b, *s.shape), t.expand(b, *t.shape)

    # ------------------------------------------------------------------ #
    def forward(self, fields: torch.Tensor, out_shape: tuple[int, int] | None = None,
                chart_override: TriangularMap | SymmetricMap | None = None
                ) -> tuple[torch.Tensor, dict]:
        """``fields``: ``(B, C, P1, P2)`` -> prediction ``(B, Q1, Q2)`` and diagnostics.

        ``chart_override`` replaces the mesh the model would build from its own
        first prediction (a diagnostic: the same trained operator on an oracle
        mesh; its batch and grid must match the model's)."""
        if chart_override is not None and self.mesh == "uniform":
            raise ValueError("a chart override needs mesh != 'uniform'")
        if fields.dim() != 4 or fields.shape[1] != self.in_fields:
            raise ValueError(f"expected (B, {self.in_fields}, P1, P2), got {tuple(fields.shape)}")
        b = fields.shape[0]
        q1, q2 = out_shape if out_shape is not None else tuple(fields.shape[-2:])
        like = {"dtype": fields.dtype, "device": fields.device}
        x1, x2 = torch.linspace(-1, 1, q1, **like), torch.linspace(-1, 1, q2, **like)
        phys = self._tensor_grid(b, x1, x2)
        factor = 1.0
        if self.masked:
            factor = (sample_bilinear(fields[:, 0], *phys) > 0).to(fields.dtype)

        s, t = self._tensor_grid(b, torch.linspace(-1, 1, self.grid[0], **like),
                                 torch.linspace(-1, 1, self.grid[1], **like))
        a = sample_bilinear(fields, s, t)
        v0 = self.first(torch.cat([torch.stack([s, t], -1), a.permute(0, 2, 3, 1)], -1))
        u0 = factor * sample_bilinear(v0, *phys)
        if self.second is None:
            return u0, {"first": u0, "chart": None}

        chart = self._chart(v0) if chart_override is None else chart_override
        y1, y2 = chart.nodes()
        a = sample_bilinear(fields, y1, y2)
        v = sample_bilinear(v0, y1, y2)
        logdet = chart.nodal_det().log()
        w = self.second.features(torch.cat(
            [torch.stack([y1, y2, v, logdet], -1), a.permute(0, 2, 3, 1)], -1))
        back = chart.inverse_tensor(x1, x2)
        if self.decoder == "linear":
            v = v + self.second.head(w).squeeze(-1)
            u = sample_bilinear(v, *back)
        else:
            z = sample_bilinear(torch.cat([v.unsqueeze(1), w.permute(0, 3, 1, 2)], 1), *back)
            u = z[:, 0] + self.second.head(z[:, 1:].permute(0, 2, 3, 1)).squeeze(-1)
        return factor * u, {"first": u0, "chart": chart}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
