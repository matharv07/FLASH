"""LipsNet++ (Song et al., ICML 2025; docs/references/9968_LipsNet_Unifying_Filter_a.pdf) for the Plan A actor.

Two parts, as in the paper's Algorithm 1:

* Fourier filter layer (sec. 3.2, eqs. 3-5): the last N observations form an N x D matrix x; X = FFT2(x); its
  half-spectrum (real input, so the other half is the conjugate mirror) is multiplied element-wise by a trainable
  complex matrix H; the filtered history is IFFT2 of the result. ``irfft2`` restores the conjugate symmetry, which is
  the paper's ``symmetrize``. The loss adds lambda_h * ||H||_F so frequencies the policy does not need shrink to zero.
  H starts at all-ones, i.e. no filtering, so the network at initialization is exactly the plain one.
* Jacobian penalty (sec. 3.3, eq. 7): the loss adds lambda_k * ||d f / d o_filtered||_2 (matrix 2-norm), f =
  everything after the filter. Computed in the PPO update (plan_a_ppo.py) with :func:`jacobian_norm`.

Where it sits in Plan A: on the normalized 20 x 60 history, before the encoder. The paper feeds only the newest
filtered frame to its controller; Plan A's encoder reads the whole history, so it gets the whole filtered history and
the head gets the newest filtered frame (Plan A's architecture is otherwise unchanged).

Inference: once trained, the filter is a fixed linear map of the history, so :meth:`FourierFilter.folded` turns it
into one matrix (:class:`FoldedFilter`) for the TorchScript export; no FFT is needed on the robot.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FourierFilter(nn.Module):
    """Flat term-major history [B, H*F] -> filtered flat term-major history [B, H*F]."""

    def __init__(self, history: int, frame_dim: int, frame_index: torch.Tensor) -> None:
        super().__init__()
        self.history = int(history)
        self.frame_dim = int(frame_dim)
        half = self.frame_dim // 2 + 1
        self.h_real = nn.Parameter(torch.ones(self.history, half))
        self.h_imag = nn.Parameter(torch.zeros(self.history, half))
        self.register_buffer("frame_index", frame_index.clone(), persistent=False)
        self.register_buffer("inverse_index", torch.argsort(frame_index), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = x[:, self.frame_index].view(x.shape[0], self.history, self.frame_dim)   # [B, N, D] oldest first
        spec = torch.fft.rfft2(frames, dim=(-2, -1))                                        # half spectrum
        spec = spec * torch.complex(self.h_real, self.h_imag)
        out = torch.fft.irfft2(spec, s=(self.history, self.frame_dim), dim=(-2, -1))
        return out.reshape(x.shape[0], -1)[:, self.inverse_index]

    def h_norm(self) -> torch.Tensor:
        """||H||_F of the complex filter matrix."""
        return torch.sqrt(self.h_real.pow(2).sum() + self.h_imag.pow(2).sum())

    @torch.no_grad()
    def folded(self) -> "FoldedFilter":
        """The same filter as one matrix: y = x @ A (exact up to float rounding)."""
        n = self.history * self.frame_dim
        eye = torch.eye(n, device=self.h_real.device, dtype=self.h_real.dtype)
        return FoldedFilter(self.forward(eye))


class FoldedFilter(nn.Module):
    """Export form of :class:`FourierFilter`: a fixed [H*F, H*F] matrix (TorchScript-friendly, no complex ops)."""

    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("matrix", matrix.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.matrix


def jacobian_norm(f, x: torch.Tensor) -> torch.Tensor:
    """Batch mean of ||d f(x) / d x||_2, the matrix 2-norm (largest singular value) of each sample's Jacobian.

    The paper's norm: "Throughout the paper, ||.|| denotes the 2-norm of a vector or a matrix" (sec. 3.1, footnote);
    Appendix A proves this norm approximates the local Lipschitz constant. The full Jacobian J (outputs x inputs,
    16 x 1200 here) comes from one batched backward pass; sigma_max(J) = sqrt(lambda_max(J J^T)) on the small
    16 x 16 matrix (same value as an SVD, about 4x faster on GPU). ``create_graph=True`` keeps the penalty
    differentiable w.r.t. f's weights. ``x`` is detached: the penalty acts on f only, as in Algorithm 1.
    """
    x = x.detach().requires_grad_(True)
    y = f(x)
    eye = torch.eye(y.shape[1], device=x.device, dtype=y.dtype).unsqueeze(1).expand(y.shape[1], *y.shape)
    (jac,) = torch.autograd.grad(y, x, grad_outputs=eye, is_grads_batched=True, create_graph=True)
    jac = jac.transpose(0, 1)                                    # [B, outputs, inputs]
    gram = jac @ jac.transpose(1, 2)                             # [B, outputs, outputs]
    return torch.linalg.eigvalsh(gram)[:, -1].clamp(min=1e-12).sqrt().mean()
