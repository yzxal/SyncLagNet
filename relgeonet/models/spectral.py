"""Matrix logarithm used by the AugCov replacement.

Its Frechet derivative has a finite analytic limit at repeated eigenvalues.
The archived forward calculation retains the input precision.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=32)
def _effective_floor(eps: float, dtype: torch.dtype) -> float:
    """Match the scalar rounding of clamp(min=eps) in the forward dtype.

    CPU conversion avoids adding a GPU synchronization to every forward call.
    """
    return float(torch.tensor(eps, dtype=dtype, device="cpu").item())


def _loewner_clamped_log(eigenvalues: torch.Tensor, eps: float) -> torch.Tensor:
    """Return stable, symmetric nonnegative divided differences in FP64.

    The denominator is the RAW eigenvalue gap, including when one eigenvalue
    is clipped. Using the gap after clipping would implement another derivative.
    """
    raw = eigenvalues.to(torch.float64)
    clipped = raw.clamp(min=eps)
    raw_gap = (raw.unsqueeze(-1) - raw.unsqueeze(-2)).abs()
    lo = torch.minimum(clipped.unsqueeze(-1), clipped.unsqueeze(-2))
    hi = torch.maximum(clipped.unsqueeze(-1), clipped.unsqueeze(-2))
    numerator = torch.log1p((hi - lo) / lo)
    nonzero = raw_gap > 0
    quotient = numerator / torch.where(nonzero, raw_gap, torch.ones_like(raw_gap))
    derivative = torch.where(raw >= eps, clipped.reciprocal(), torch.zeros_like(raw))
    return torch.where(nonzero, quotient, derivative.unsqueeze(-1))


class _StableSpectralLog(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c: torch.Tensor, eps: float) -> torch.Tensor:
        # Keep this operation sequence identical to original matrix_log_spd.
        orig_shape = c.shape
        d = int(orig_shape[-1])
        flat = c.reshape(-1, d, d)
        evals, evecs = torch.linalg.eigh(flat)
        ctx.save_for_backward(evals, evecs)
        ctx.eps = _effective_floor(eps, c.dtype)
        ctx.orig_shape = orig_shape
        ctx.input_dtype = c.dtype
        evals = evals.clamp(min=eps)
        log_evals = torch.log(evals)
        log_c = evecs @ torch.diag_embed(log_evals) @ evecs.transpose(-1, -2)
        return log_c.reshape(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        evals, evecs = ctx.saved_tensors
        d = int(ctx.orig_shape[-1])
        q = evecs.to(torch.float64)
        cotangent = grad_output.reshape(-1, d, d).to(torch.float64)
        cotangent = (cotangent + cotangent.transpose(-1, -2)) * 0.5
        local_grad = q.transpose(-1, -2) @ cotangent @ q
        loewner = _loewner_clamped_log(evals, ctx.eps)
        grad_c = q @ (loewner * local_grad) @ q.transpose(-1, -2)
        grad_c = (grad_c + grad_c.transpose(-1, -2)) * 0.5
        return grad_c.to(ctx.input_dtype).reshape(ctx.orig_shape), None


def matrix_log_spd(c: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """First-order differentiable spectral log for real symmetric matrices.

    FP32 input retains the original FP32 forward exactly. Double input is
    supported for derivative checks. No regularizer, eigenvalue floor, model
    dimensionality, loss, optimizer, or training protocol is changed here.
    """
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if c.ndim < 2 or c.shape[-1] != c.shape[-2] or c.shape[-1] == 0:
        raise ValueError("c must have nonempty square trailing dimensions")
    if c.dtype not in (torch.float32, torch.float64):
        raise TypeError("matrix_log_spd supports real FP32 and FP64 inputs")
    return _StableSpectralLog.apply(c, eps)


__all__ = ["matrix_log_spd"]
