"""
AURA-v2-Fast PyTorch Python API
===============================
Automatically loads the compiled native LibTorch C++ extension (`aura_torch._C`)
which registers `torch.ops.aura_ops.aura_v2_fast` and `torch.ops.aura_ops.aura_v2_fast_`.
Falls back gracefully to pure algebraic `torch.rsqrt` on CUDA/MPS GPUs or before compilation.
"""

import torch
import torch.nn as nn

_HAS_CPP_EXT = False
try:
    import aura_torch._C  # noqa: F401  (registers torch.ops.aura_ops.*)
    _HAS_CPP_EXT = True
except ImportError:
    _HAS_CPP_EXT = False

AURA_F_INV_TAU = 1.0 / 3.0
AURA_F_C_ODD   = 0.55
AURA_F_HALF_A  = 0.58
AURA_F_MU      = 0.2502216915
AURA_F_GAMMA   = 1.1494823228


def _aura_v2_fast_fallback(x: torch.Tensor) -> torch.Tensor:
    """Pure algebraic PyTorch op (zero exp/tanh/asinh) — works on CUDA, MPS, XPU & torch.compile."""
    r = torch.rsqrt(1.0 + x * x)
    t = x * r
    core = AURA_F_HALF_A * x + (0.5 * x + AURA_F_C_ODD) * t
    z = core * AURA_F_INV_TAU
    inv_w = torch.sqrt(torch.rsqrt(1.0 + z * z))
    return AURA_F_GAMMA * (core * inv_w - AURA_F_MU)


def aura_v2_fast(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """
    Functional AURA-v2-Fast activation.
    - On CPU (when compiled): calls native zero-division AVX-512/AVX2 C++ ATen op.
    - On CUDA/MPS: calls pure algebraic `torch.rsqrt` path (zero transcendentals).
    Note: `inplace=True` is intended for inference (`torch.no_grad()` / `requires_grad=False`).
    """
    if _HAS_CPP_EXT and x.device.type == "cpu" and x.dtype in (
        torch.float32, torch.float64, torch.bfloat16, torch.float16
    ):
        if inplace and not x.requires_grad:
            return torch.ops.aura_ops.aura_v2_fast_(x)
        return torch.ops.aura_ops.aura_v2_fast(x)
    return _aura_v2_fast_fallback(x)


class AURAv2Fast(nn.Module):
    """Drop-in replacement for nn.ReLU, nn.GELU, nn.SiLU, nn.Mish."""
    def __init__(self, inplace: bool = False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return aura_v2_fast(x, inplace=self.inplace)

    def extra_repr(self) -> str:
        return f"inplace={self.inplace}, native_cpp={_HAS_CPP_EXT}"


def replace_activations(
    model: nn.Module,
    target_types=(nn.ReLU, nn.GELU, nn.SiLU, nn.Mish, nn.LeakyReLU),
    inplace: bool = False,
) -> int:
    """
    Recursively replaces all standard activations in any PyTorch / HuggingFace model
    with AURAv2Fast. Returns the number of replaced layers.
    """
    replaced = 0
    for name, child in model.named_children():
        if isinstance(child, target_types):
            setattr(model, name, AURAv2Fast(inplace=inplace))
            replaced += 1
        else:
            replaced += replace_activations(child, target_types=target_types, inplace=inplace)
    return replaced
