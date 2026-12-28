r"""DeepONet baseline: branch--trunk inner product (Lu et al., Nat. Mach. Intell. 2021).

A compact re-implementation of the published architecture, not the authors' code.
The *branch* encodes the input function sampled at fixed sensors, the *trunk*
encodes the query coordinates, and the prediction is their inner product plus one
learnable bias,

.. math::
    \mathcal G(a)(x) \;=\; \sum_{k=1}^{p} \mathrm{br}_k\big(a\big)\,\mathrm{tr}_k(x) + \beta,

with :math:`p` basis functions.  The trunk is a fixed set of functions of the
coordinates, so -- whatever the branch learns -- the operator takes values in a
fixed :math:`p`-dimensional space of functions on the query domain, and the floor
of Theorem T2 applies to that space.  This is the reason the baseline is
informative against the per-sample mesh: it is a *linear decoder* whose basis the
training is free to shape, but whose resolution is fixed.

Differences from the published code: GELU activations, and the sensor layout and
width of this benchmark; the parameter count is matched to the two-stage arms of
the adaptivity study (620,241 against 620,778) and is recorded in every run JSON.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["DeepONet"]


class DeepONet(nn.Module):
    """Branch--trunk operator on fields given on a tensor grid, at arbitrary points."""

    def __init__(self, sensors: int = 512, p: int = 128,
                 branch: tuple[int, ...] = (640, 336), trunk: tuple[int, ...] = (128, 128),
                 coords: int = 2) -> None:
        super().__init__()
        self.sensors, self.p, self.coords = int(sensors), int(p), int(coords)
        self.branch = self._mlp(sensors, branch, p)
        self.trunk = self._mlp(coords, trunk, p)
        self.bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _mlp(d_in: int, hidden: tuple[int, ...], d_out: int) -> nn.Sequential:
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        layers.append(nn.Linear(d, d_out))
        return nn.Sequential(*layers)

    def forward(self, fields: torch.Tensor, points: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, dict]:
        """``fields`` ``(B, C, P1, P2)``; prediction on ``points`` ``(B, M, coords)``,
        or on the grid of ``fields`` if ``points`` is ``None`` -- ``(B, M)`` or
        ``(B, P1, P2)``."""
        if fields.dim() != 4:
            raise ValueError(f"expected (B, C, P1, P2), got {tuple(fields.shape)}")
        b = fields.shape[0]
        br = self.branch(fields[:, 0, 0, :].reshape(b, -1))          # (B, p)
        full = points is None
        if full:
            p1, p2 = fields.shape[-2:]
            g = torch.stack(torch.meshgrid(torch.linspace(-1, 1, p1).to(fields),
                                           torch.linspace(-1, 1, p2).to(fields),
                                           indexing="ij"), -1).reshape(1, -1, self.coords)
            points = g.expand(b, -1, -1)
        tr = self.trunk(points)                                      # (B, M, p)
        u = (tr * br.unsqueeze(1)).sum(-1) + self.bias
        return (u.reshape(b, *fields.shape[-2:]) if full else u), {"chart": None}

    def count_parameters(self) -> int:
        return sum(q.numel() for q in self.parameters() if q.requires_grad)
