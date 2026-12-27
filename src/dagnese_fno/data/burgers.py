r"""Viscous Burgers solutions from the Cole--Hopf formula (no time stepping).

.. math:: u_t + u u_x = \nu u_{xx},\qquad x\in[-1,1]\ \text{periodic},\quad t\in[0,1].

With :math:`U_0'=u_0`,

.. math::
    u(x,t)=\frac{\int \frac{x-y}{t}\,e^{-G/2\nu}\,dy}{\int e^{-G/2\nu}\,dy},\qquad
    G(y)=U_0(y)+\frac{(x-y)^2}{2t},

evaluated by the trapezoidal rule in log-sum-exp form.  The data therefore carry
a quadrature error only (checked against a refined quadrature in the tests), and
the location, number and strength of the viscous shocks differ for every initial
condition: the setting in which one mesh cannot serve all samples.
"""

from __future__ import annotations

import math

import torch

__all__ = ["burgers_dataset"]


def burgers_dataset(nu: float, n_samples: int, nx: int = 512, nt: int = 16, t_final: float = 1.0,
                    n_quad: int = 1024, k_max: int = 4, seed: int = 0) -> dict:
    """Random band-limited initial data with unit amplitude and their exact solutions.

    Returns ``u`` ``(S, nt, nx)`` (row 0 is the initial condition), ``x`` and ``t``.
    """
    if nu <= 0:
        raise ValueError("the viscosity must be positive")
    gen = torch.Generator().manual_seed(int(seed))
    dt = torch.float64
    k = torch.arange(1, k_max + 1, dtype=dt)
    a = torch.randn(n_samples, k_max, generator=gen, dtype=dt) / k
    b = torch.randn(n_samples, k_max, generator=gen, dtype=dt) / k
    ref = -1 + 2 * torch.arange(1024, dtype=dt) / 1024

    def initial(z: torch.Tensor) -> torch.Tensor:
        ph = math.pi * k[:, None] * z[None]
        return a @ torch.cos(ph) + b @ torch.sin(ph)

    amp = initial(ref).abs().amax(dim=1, keepdim=True)
    a, b = a / amp, b / amp
    y = -1 + 2 * torch.arange(n_quad, dtype=dt) / n_quad
    ph = math.pi * k[:, None] * y[None]
    prim = (a / (math.pi * k)) @ torch.sin(ph) - (b / (math.pi * k)) @ torch.cos(ph)
    x = torch.linspace(-1, 1, nx, dtype=dt)
    t = torch.linspace(0, t_final, nt, dtype=dt)
    out = torch.empty(n_samples, nt, nx, dtype=torch.float32)
    out[:, 0] = initial(x).float()
    # |x - y| <= t max|u0| + a few heat-kernel widths, hence three periods suffice
    yy = torch.cat([y - 2, y, y + 2])
    phase = torch.cat([prim] * 3, dim=1) / (2 * nu)
    for it in range(1, nt):
        tt = float(t[it])
        d = x[:, None] - yy[None]
        reach = tt + 8 * math.sqrt(2 * nu * tt)
        kernel = torch.where(d.abs() <= reach, -(d**2) / (4 * nu * tt),
                             torch.tensor(-math.inf, dtype=dt)).float()
        slope = (d / tt).float()
        for s in range(0, n_samples, 8):
            w = torch.softmax(kernel[None] - phase[s:s + 8, None, :].float(), dim=-1)
            out[s:s + 8, it] = (w * slope).sum(-1)
    return {"u": out, "x": x.float(), "t": t.float()}
