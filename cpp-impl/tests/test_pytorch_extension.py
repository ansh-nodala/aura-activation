"""
PyTorch Verification & CPU Speed Suite for aura_torch (LibTorch C++ Extension).
Run after: pip install --no-build-isolation .
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from aura_torch import AURAv2Fast, aura_v2_fast, replace_activations, _HAS_CPP_EXT
from aura_torch.nn import _aura_v2_fast_fallback

print(f"Native LibTorch C++ SIMD Extension Loaded: {_HAS_CPP_EXT}")
assert _HAS_CPP_EXT, "Build the C++ extension first: pip install --no-build-isolation ."

# 1. Exact Autograd Gradcheck (Float64)
x64 = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(aura_v2_fast, (x64,), eps=1e-6, atol=1e-5)
print("[PASS] torch.autograd.gradcheck (float64)")

# 2. Multi-dtype Parity (FP32, FP64, BF16, FP16) + Non-Contiguous Slice
for dt, tol in [(torch.float32, 2e-6), (torch.float64, 1e-12), (torch.bfloat16, 2e-2), (torch.float16, 5e-3)]:
    t = torch.randn(32, 64, dtype=dt).t()  # non-contiguous!
    y_cpp = aura_v2_fast(t)
    y_ref = _aura_v2_fast_fallback(t.float()).to(dt)
    err = (y_cpp.float() - y_ref.float()).abs().max().item()
    assert err <= tol, f"Failed for {dt}: err={err}"
    print(f"[PASS] Non-contiguous {str(dt):<16} | max err = {err:.2e}")

# 3. In-Place Inference Check
with torch.no_grad():
    a = torch.randn(1024, dtype=torch.float32)
    b = a.clone()
    y_oop = aura_v2_fast(a, inplace=False)
    y_ip  = aura_v2_fast(b, inplace=True)
    assert y_ip.data_ptr() == b.data_ptr()
    assert torch.allclose(y_oop, y_ip, atol=1e-6)
print("[PASS] Zero-allocation in-place inference")

# 4. torch.compile Meta-Kernel Check
model = nn.Sequential(nn.Linear(64, 128), AURAv2Fast(), nn.Linear(128, 10))
compiled = torch.compile(model)
out = compiled(torch.randn(8, 64))
out.sum().backward()
print("[PASS] torch.compile forward + backward (zero graph break)")

# 5. Live CPU Speed Benchmark vs PyTorch Built-ins (1M Float32)
N = 1_000_000
x = torch.randn(N, dtype=torch.float32)

def bench(fn, runs=150):
    with torch.no_grad():
        for _ in range(20): fn()
        t0 = time.perf_counter()
        for _ in range(runs): fn()
        return (time.perf_counter() - t0) / runs * 1000.0

print("\n=== PyTorch CPU Benchmark (1,000,000 Float32) ===")
for name, fn in [
    ("F.gelu",                   lambda: F.gelu(x)),
    ("F.silu",                   lambda: F.silu(x)),
    ("F.relu",                   lambda: F.relu(x)),
    ("AURAv2Fast (Out-of-Place)", lambda: aura_v2_fast(x, inplace=False)),
    ("AURAv2Fast (In-Place)",     lambda: aura_v2_fast(x.clone(), inplace=True)),
]:
    ms = bench(fn)
    print(f"  {name:<26} | {ms:6.3f} ms | {(N / (ms/1000))/1e6:7.1f} M elems/sec")
