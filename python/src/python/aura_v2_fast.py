"""
AURA-v2-Fast: Pure Algebraic CPU-Optimized Activation Function
==============================================================
Zero transcendental functions (no exp, tanh, log, arcsinh).
Supports:
  1. Native C99 AVX2/AVX-512 SIMD + OpenMP backend (via aura_cpu_binding.py)
  2. Pure vectorized NumPy fallback
  3. Drop-in PyTorch nn.Module (with native CPU kernel autograd hook + torch.compile friendly pure op)
"""

import numpy as np

AURA_F_TAU = 3.0
AURA_F_INV_TAU = 1.0 / 3.0
AURA_F_C_ODD = 0.55
AURA_F_ALPHA = 0.08
AURA_F_HALF_A = 0.58
AURA_F_MU = 0.2502216915
AURA_F_GAMMA = 1.1494823228


def aura_v2_fast_numpy(x: np.ndarray) -> np.ndarray:
    """Pure algebraic NumPy forward pass (zero exp/tanh/arcsinh)."""
    r = 1.0 / np.sqrt(1.0 + x * x)
    t = x * r
    core = AURA_F_HALF_A * x + (0.5 * x + AURA_F_C_ODD) * t
    z = core * AURA_F_INV_TAU
    q = 1.0 + z * z
    w = np.sqrt(np.sqrt(q))
    return AURA_F_GAMMA * (core / w - AURA_F_MU)


def d_aura_v2_fast_numpy(x: np.ndarray) -> np.ndarray:
    """Exact analytical derivative of AURA-v2-Fast in NumPy."""
    r2 = 1.0 / (1.0 + x * x)
    r = np.sqrt(r2)
    t = x * r
    core = AURA_F_HALF_A * x + (0.5 * x + AURA_F_C_ODD) * t
    dcore = AURA_F_HALF_A + 0.5 * t + (0.5 * x + AURA_F_C_ODD) * (r * r2)
    z = core * AURA_F_INV_TAU
    z2 = z * z
    q = 1.0 + z2
    w = np.sqrt(np.sqrt(q))
    dpsi = (1.0 + 0.5 * z2) / (w * q)
    return AURA_F_GAMMA * dpsi * dcore


try:
    import torch
    import torch.nn as nn
    from aura_cpu_binding import (
        HAS_NATIVE_CPU_KERNEL,
        aura_v2_fast_forward_cpu,
        aura_v2_fast_backward_cpu,
    )

    class _AURAv2FastCPUFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x)
            y_np = aura_v2_fast_forward_cpu(x.detach().contiguous().numpy())
            return torch.from_numpy(y_np)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            (x,) = ctx.saved_tensors
            dx_np = aura_v2_fast_backward_cpu(
                x.detach().contiguous().numpy(),
                grad_output.detach().contiguous().numpy(),
            )
            return torch.from_numpy(dx_np)

    class AURAv2Fast(nn.Module):
        """
        Drop-in PyTorch activation:
          - On CPU (when libaura_cpu.so is built): dispatches to fused C99 AVX2/AVX-512 + OpenMP kernel.
          - On GPU / torch.compile / fallback: executes pure algebraic rsqrt ops (zero exp/tanh/asinh).
        """
        def __init__(self, use_native_cpu: bool = True):
            super().__init__()
            self.use_native_cpu = use_native_cpu and HAS_NATIVE_CPU_KERNEL

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_native_cpu and x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64):
                return _AURAv2FastCPUFunction.apply(x)
            r = torch.rsqrt(1.0 + x * x)
            t = x * r
            core = AURA_F_HALF_A * x + (0.5 * x + AURA_F_C_ODD) * t
            z = core * AURA_F_INV_TAU
            w = torch.rsqrt(torch.rsqrt(1.0 + z * z))  # (1 + z^2)^(-1/4) -> 1/w directly!
            return AURA_F_GAMMA * (core * w - AURA_F_MU)

except ImportError:
    pass
