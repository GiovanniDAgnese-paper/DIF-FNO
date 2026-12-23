"""Fourier (spectral) convolution layer for the FNO backbone."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["SpectralConv2d", "TruncatedSpectralConv2d"]


class SpectralConv2d(nn.Module):
    """2-D spectral convolution: learn a multiplier on the lowest Fourier modes.

    The layer applies

    .. math::
        (\\mathcal K v)(x) = \\mathcal F^{-1}\\big(R_\\theta \\cdot \\mathcal F v\\big)

    where :math:`R_\\theta` acts only on the ``modes1 x modes2`` lowest modes.
    Real inputs are handled with ``rfft2``/``irfft2``; the number of retained
    modes is clamped to the Nyquist limit at runtime, so the same module can be
    evaluated on grids of different resolutions.

    Parameters
    ----------
    in_channels, out_channels:
        Channel dimensions.
    modes1, modes2:
        Number of Fourier modes kept along each axis (clamped at runtime).
    init:
        ``"v4"`` reproduces the initialisation used in the published DIF-FNO v4
        runs (real part :math:`\\sim U(0, 1) / (c_{in} c_{out})`, zero imaginary
        part); ``"normal"`` uses a complex normal initialisation with matched
        variance, which is the recommended default for new work.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        init: str = "v4",
    ) -> None:
        super().__init__()
        if modes1 < 1 or modes2 < 1:
            raise ValueError("number of modes must be >= 1")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        if init not in ("v4", "normal"):
            raise ValueError(f"unknown init '{init}'")

        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, self.modes1, self.modes2)
        if init == "v4":
            w1 = scale * torch.rand(*shape, dtype=torch.cfloat)
            w2 = scale * torch.rand(*shape, dtype=torch.cfloat)
        else:
            # Complex normal with variance `scale` per real/imag component.
            std = math.sqrt(0.5 * scale)
            w1 = torch.randn(*shape, dtype=torch.cfloat) * std
            w2 = torch.randn(*shape, dtype=torch.cfloat) * std
        self.weight1 = nn.Parameter(w1)
        self.weight2 = nn.Parameter(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """:math:`x`: ``(B, C_in, H, W)`` -> ``(B, C_out, H, W)``."""
        if x.dim() != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        dtype = torch.promote_types(x.dtype, torch.float32)
        if x.dtype.is_complex:
            xf = torch.fft.fft2(x)
            mode = "full"
        else:
            xf = torch.fft.rfft2(x.to(dtype))
            mode = "half"
        n_modes_h = xf.size(-2)
        n_modes_w = xf.size(-1)
        # On a grid with fewer than 2 * modes1 rows the two blocks are cut at the
        # Nyquist frequency: they may not overlap, and each frequency k keeps the
        # weight it has on a finer grid (row -m of the spectrum is k = -m).
        pos = min(self.modes1, (n_modes_h + 1) // 2)
        neg = min(self.modes1, n_modes_h // 2)
        m2 = min(self.modes2, n_modes_w)

        out = torch.zeros(
            xf.size(0), self.out_channels, n_modes_h, n_modes_w,
            dtype=xf.dtype, device=x.device,
        )
        w1 = self.weight1.to(xf.dtype)[..., :pos, :m2]
        w2 = self.weight2.to(xf.dtype)[..., self.modes1 - neg:, :m2]
        lo = n_modes_h - neg
        out[:, :, :pos, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :pos, :m2], w1)
        out[:, :, lo:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, lo:, :m2], w2)

        if mode == "half":
            return torch.fft.irfft2(out, s=(x.size(-2), x.size(-1))).to(x.dtype)
        return torch.fft.ifft2(out, s=(x.size(-2), x.size(-1))).to(x.dtype)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"in={self.in_channels}, out={self.out_channels}, "
                f"modes=({self.modes1}, {self.modes2})")


class TruncatedSpectralConv2d(SpectralConv2d):
    r"""The same operator as :class:`SpectralConv2d`, evaluated without the FFT.

    Only ``2 * modes1 * modes2`` coefficients of the transform are used, so they
    are computed as two matrix products with the needed rows of the DFT matrix:
    :math:`O(N_1N_2(m_1+m_2))` real operations in BLAS-3 kernels instead of a
    complete FFT whose output is mostly discarded.  Same parameters, same state
    dictionary, same output up to rounding (tested); with 6 x 16
    modes it is 1.3 (16 x 64) to 9.8 (40 x 512) times faster than the FFT on the CPU
    of the paper (``scripts/bench_adaptivity.py``, ``results/adaptivity/timing.json``).

    Differences: real inputs only, and a grid with fewer than ``2 * modes1`` rows
    raises an error instead of cutting the mode blocks.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int,
                 init: str = "normal") -> None:
        super().__init__(in_channels, out_channels, modes1, modes2, init=init)
        self._cache: dict = {}

    def _matrices(self, n1: int, n2: int, like: torch.Tensor) -> tuple[torch.Tensor, ...]:
        key = (n1, n2, like.dtype, like.device)
        if key not in self._cache:
            m1, m2 = self.modes1, self.modes2
            if 2 * m1 > n1 or m2 > n2 // 2:
                raise ValueError(f"grid {(n1, n2)} is too small for modes {(m1, m2)}")
            k1 = torch.cat([torch.arange(m1), torch.arange(-m1, 0)]).double()
            k2 = torch.arange(m2).double()
            a1 = 2 * math.pi * torch.outer(torch.arange(n1).double(), k1) / n1
            a2 = 2 * math.pi * torch.outer(torch.arange(n2).double(), k2) / n2
            mult = torch.full((m2,), 2.0, dtype=torch.float64)
            mult[0] = 1.0
            cdtype = torch.complex64 if like.dtype == torch.float32 else torch.complex128
            fwd1 = torch.complex(a1.cos(), -a1.sin()).T.contiguous().to(cdtype)
            inv1 = torch.complex(a1.cos(), a1.sin()).to(cdtype)
            fwd2 = torch.cat([a2.cos(), -a2.sin()], 1)
            inv2 = torch.cat([a2.cos() * mult, -a2.sin() * mult], 1).T.contiguous() / (n1 * n2)
            self._cache[key] = tuple(t.to(like.device) for t in (
                fwd1, fwd2.to(like.dtype), inv1, inv2.to(like.dtype)))
        return self._cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.is_complex():
            raise ValueError("expected a real (B, C, H, W) tensor")
        b, c, n1, n2 = x.shape
        m1, m2 = self.modes1, self.modes2
        fwd1, fwd2, inv1, inv2 = self._matrices(n1, n2, x)
        y = x @ fwd2                                                # (B, C, N1, 2 m2)
        y = fwd1 @ torch.complex(y[..., :m2], y[..., m2:])          # (B, C, 2 m1, m2)
        y = y.permute(2, 3, 0, 1).reshape(2 * m1 * m2, b, c)
        w = torch.cat([self.weight1, self.weight2], dim=2).permute(2, 3, 0, 1)
        y = torch.bmm(y, w.reshape(2 * m1 * m2, c, self.out_channels).to(y.dtype))
        y = y.reshape(2 * m1, m2, b, self.out_channels).permute(2, 3, 0, 1)
        y = inv1 @ y                                                # (B, C', N1, m2)
        return torch.cat([y.real, y.imag], dim=-1) @ inv2
