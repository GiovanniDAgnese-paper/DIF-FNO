r"""A geometry-manifold benchmark: screened Poisson on random domains.

.. math:: u-\delta^2\Delta u=f\ \text{in }\Omega_\omega,\qquad u=0\ \text{on }\partial\Omega_\omega .

Every sample has its **own domain** (a random star-shaped blob, half of the time
with an interior hole) and its own smooth source.  For small :math:`\delta` the
solution is :math:`f` up to a boundary layer of width :math:`\delta` that follows
the boundary, so the optimal mesh is a function of the geometry.  This is the
benchmark Open Question 2 of ``docs/DESIGN_NOTES.md`` asked for: the repository's
Darcy problem gives all samples of a data set the same domain, and there a
per-sample chart has nothing to adapt to.

The 5-point system is solved directly on a ``fine`` grid and restricted to every
other node.  The input is the signed distance to the boundary, not a binary
mask, so that a coarse grid knows the boundary to sub-cell accuracy: withholding
that from the uniform baseline would favour adaptive meshes.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

__all__ = ["random_domain", "solve_screened", "screened_dataset"]


def random_domain(rng: np.random.Generator, n: int) -> np.ndarray:
    """Boolean mask of a random star-shaped domain, with probability 1/2 with a hole."""
    x = np.linspace(-1, 1, n)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    cx, cy = rng.uniform(-0.15, 0.15, 2)
    ang, rad = np.arctan2(yy - cy, xx - cx), np.hypot(xx - cx, yy - cy)
    base = rng.uniform(0.5, 0.7)
    shape = np.ones_like(xx)
    for k in range(2, 6):
        c, s = rng.normal(0, 0.22 / k, 2)
        shape += c * np.cos(k * ang) + s * np.sin(k * ang)
    level = np.minimum(base * np.clip(shape, 0.45, 1.35), 0.8) - rad
    if rng.random() < 0.5:
        hr = rng.uniform(0.1, 0.18)
        hx, hy = cx + rng.uniform(-0.12, 0.12), cy + rng.uniform(-0.12, 0.12)
        level = np.minimum(level, np.hypot(xx - hx, yy - hy) - hr)
    mask = level > 0
    mask[0] = mask[-1] = mask[:, 0] = mask[:, -1] = False
    return mask


def _source(rng: np.random.Generator, n: int) -> np.ndarray:
    x = (np.linspace(-1, 1, n) + 1) / 2
    xx, yy = np.meshgrid(x, x, indexing="ij")
    f = np.ones_like(xx)
    for k in range(3):
        for m in range(3):
            f += (rng.normal(0, 0.35 / (1 + k + m)) * np.cos(math.pi * k * xx)
                  * np.cos(math.pi * m * yy))
    return f


def solve_screened(mask: np.ndarray, f: np.ndarray, delta: float) -> np.ndarray:
    """Direct solve of the 5-point discretisation with zero values off the mask."""
    n = mask.shape[0]
    inside = np.nonzero(mask.ravel())[0]
    index = -np.ones(n * n, dtype=int)
    index[inside] = np.arange(inside.size)
    c = delta**2 * (n - 1) ** 2 / 4.0
    rows, cols = [np.arange(inside.size)], [np.arange(inside.size)]
    vals = [np.full(inside.size, 1 + 4 * c)]
    for off in (1, -1, n, -n):
        j = index[inside + off]
        keep = j >= 0
        rows.append(np.nonzero(keep)[0])
        cols.append(j[keep])
        vals.append(np.full(int(keep.sum()), -c))
    mat = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                     shape=(inside.size, inside.size)).tocsc()
    u = np.zeros(n * n)
    u[inside] = spsolve(mat, f.ravel()[inside])
    return u.reshape(n, n)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Signed distance to the boundary (positive inside), half-cell corrected."""
    h = 2.0 / (mask.shape[0] - 1)
    return h * np.where(mask, distance_transform_edt(mask) - 0.5,
                        0.5 - distance_transform_edt(~mask))


def screened_dataset(delta: float, n_samples: int, fine: int = 257, seed: int = 0) -> dict:
    """``distance``, ``source`` and ``u``, each ``(S, n, n)`` with ``n = (fine + 1) // 2``."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    if fine % 2 == 0:
        raise ValueError("fine must be odd")
    rng = np.random.default_rng(int(seed))
    dist, src, sol = [], [], []
    for _ in range(n_samples):
        mask = random_domain(rng, fine)
        f = _source(rng, fine)
        sol.append(solve_screened(mask, f, delta)[::2, ::2])
        dist.append(signed_distance(mask)[::2, ::2])
        src.append(f[::2, ::2])
    return {k: torch.tensor(np.stack(v), dtype=torch.float32)
            for k, v in (("distance", dist), ("source", src), ("u", sol))}
