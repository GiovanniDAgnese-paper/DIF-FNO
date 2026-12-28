r"""A two-dimensional travelling shock: one exact solution per input, per time level.

.. math::
    u_t + u\,(n\cdot\nabla u) = \nu\,(n\cdot\nabla)^2 u,\qquad (x,y)\in[-1,1]^2,

with :math:`n=(\cos\theta,\sin\theta)`.  The profile varies along :math:`n` only,
so :math:`\Delta u=(n\cdot\nabla)^2u` and the equation reduces to viscous Burgers
in the coordinate :math:`\xi=x\cdot n`.  Its travelling wave gives the closed form

.. math::
    u(x,y,t) \;=\; b - \tanh\!\Big(\frac{x\cdot n - b\,t - c}{2\nu}\Big)
                \;=\; u_0\big(x - b\,t\,n\big),

a viscous shock of half-width :math:`\nu` whose **position, orientation, speed
and width all differ from sample to sample and move with time**: the setting in
which no fixed two-dimensional mesh can resolve every input, and in which the
mesh must also move between the query times of one input.

Two exact identities hold and are checked in the tests: the solution is the
initial condition translated by :math:`b\,t\,n`, and the profile satisfies the
stationary Burgers balance :math:`(u-b)\,\partial_\xi u=\nu\,\partial_{\xi\xi}u`
in closed form, so the data carry no discretisation error at all -- only the
float rounding of the grid evaluation.
"""

from __future__ import annotations

import math

import torch

__all__ = ["layer2d_dataset", "layer_solution"]


def layer_solution(theta: torch.Tensor, c: torch.Tensor, b: torch.Tensor, nu: torch.Tensor,
                   x: torch.Tensor, y: torch.Tensor, t: float) -> torch.Tensor:
    """The closed-form solution at time ``t`` for parameters of shape ``(S,)``.

    ``x`` and ``y`` are broadcastable coordinate arrays of equal shape; the result
    is ``(S, *x.shape)``.
    """
    th, c, b, nu = (torch.atleast_1d(torch.as_tensor(v, dtype=torch.float64))
                    for v in (theta, c, b, nu))
    shape = (-1, *([1] * x.dim()))                     # (S, 1, ..., 1): broadcast the params
    nx, ny = torch.cos(th).reshape(shape), torch.sin(th).reshape(shape)
    xi = nx * x + ny * y - c.reshape(shape) - b.reshape(shape) * float(t)
    return b.reshape(shape) - torch.tanh(xi / (2 * nu.reshape(shape)))


def layer2d_dataset(n_samples: int = 600, fine: int = 128,
                    times: tuple[float, ...] = (0.5, 1.0), seed: int = 0) -> dict:
    """Random shocks on the square and their exact solutions.

    Per sample: direction ``theta ~ U[0, pi)``, offset ``c ~ U[-0.6, 0.6]``,
    speed ``b ~ U[0.2, 0.6]`` and ``nu ~ log U[0.004, 0.02]``; the shock strength
    is one.  Returns ``u`` ``(S, T, fine, fine)`` (the solutions at ``times``),
    ``u0``, ``fields`` ``(S, 2, fine, fine)`` whose first channel is ``u0`` and
    whose second is a placeholder for the query time (the runner overwrites it
    per time level), the grid, the times and the parameters.
    """
    gen = torch.Generator().manual_seed(int(seed))
    dt = torch.float64
    theta = math.pi * torch.rand(n_samples, generator=gen, dtype=dt)
    c = -0.6 + 1.2 * torch.rand(n_samples, generator=gen, dtype=dt)
    b = 0.2 + 0.4 * torch.rand(n_samples, generator=gen, dtype=dt)
    nu = torch.exp(torch.empty(n_samples, dtype=dt).uniform_(
        math.log(4e-3), math.log(2e-2), generator=gen))
    x = torch.linspace(-1, 1, fine, dtype=dt)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    u0 = layer_solution(theta, c, b, nu, xx, yy, 0.0)
    out = torch.empty(n_samples, len(times), fine, fine, dtype=torch.float32)
    out[:, 0] = u0.float()
    fields = torch.zeros(n_samples, 2, fine, fine, dtype=torch.float32)
    fields[:, 0] = u0.float()
    for k, tk in enumerate(times):
        out[:, k] = layer_solution(theta, c, b, nu, xx, yy, tk).float()
    return {"u": out, "u0": u0.float(), "fields": fields, "x": x.float(),
            "t": torch.tensor(times, dtype=torch.float32), "theta": theta.float(),
            "c": c.float(), "b": b.float(), "nu": nu.float()}
