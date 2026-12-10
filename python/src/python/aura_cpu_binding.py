"""
Python ctypes binding for the native C99 SIMD + OpenMP AURA-v2-Fast CPU kernel.
Automatically falls back to pure NumPy if libaura_cpu.so is not compiled yet.
"""

import ctypes
import os
import numpy as np

_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "c_cpu", "libaura_cpu.so")
)

_lib = None
if os.path.exists(_LIB_PATH):
    _lib = ctypes.CDLL(_LIB_PATH)
    _f32_p = ctypes.POINTER(ctypes.c_float)
    _f64_p = ctypes.POINTER(ctypes.c_double)

    _lib.aura_v2_fast_forward_f32.argtypes = [_f32_p, _f32_p, ctypes.c_size_t]
    _lib.aura_v2_fast_backward_f32.argtypes = [_f32_p, _f32_p, _f32_p, ctypes.c_size_t]
    _lib.aura_v2_fast_forward_f64.argtypes = [_f64_p, _f64_p, ctypes.c_size_t]
    _lib.aura_v2_fast_backward_f64.argtypes = [_f64_p, _f64_p, _f64_p, ctypes.c_size_t]
    _lib.aura_v2_exact_forward_f32.argtypes = [_f32_p, _f32_p, ctypes.c_size_t]

HAS_NATIVE_CPU_KERNEL = _lib is not None


def aura_v2_fast_forward_cpu(x: np.ndarray) -> np.ndarray:
    """Ultra-fast fused SIMD + OpenMP forward pass for float32 or float64 arrays."""
    if not HAS_NATIVE_CPU_KERNEL:
        from aura_v2_fast import aura_v2_fast_numpy
        return aura_v2_fast_numpy(x)

    x_c = np.ascontiguousarray(x)
    y = np.empty_like(x_c)
    if x_c.dtype == np.float32:
        _lib.aura_v2_fast_forward_f32(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_c.size,
        )
    else:
        x64 = x_c.astype(np.float64, copy=False)
        y = np.empty_like(x64)
        _lib.aura_v2_fast_forward_f64(
            x64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x64.size,
        )
    return y


def aura_v2_fast_backward_cpu(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Ultra-fast fused SIMD + OpenMP backward pass for float32 or float64 arrays."""
    if not HAS_NATIVE_CPU_KERNEL:
        from aura_v2_fast import d_aura_v2_fast_numpy
        return dout * d_aura_v2_fast_numpy(x)

    x_c = np.ascontiguousarray(x)
    d_c = np.ascontiguousarray(dout, dtype=x_c.dtype)
    dx = np.empty_like(x_c)
    if x_c.dtype == np.float32:
        _lib.aura_v2_fast_backward_f32(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_c.size,
        )
    else:
        x64 = x_c.astype(np.float64, copy=False)
        d64 = d_c.astype(np.float64, copy=False)
        dx = np.empty_like(x64)
        _lib.aura_v2_fast_backward_f64(
            x64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x64.size,
        )
    return dx


def aura_v2_exact_forward_cpu_f32(x: np.ndarray) -> np.ndarray:
    """Fused C99 OpenMP forward pass for exact transcendental AURA-v2 (float32)."""
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty_like(x_c)
    _lib.aura_v2_exact_forward_f32(
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_c.size,
    )
    return y
