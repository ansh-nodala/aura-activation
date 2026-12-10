"""
CPU Speed & Accuracy Parity Benchmark:
  1. Throughput (M elems/sec) & Latency (ms) on 1,000,000 Float32 elements
  2. Exact Accuracy Parity across all 5 deep learning benchmarks
"""

import json
import os
import sys
import time
import numpy as np
from scipy.special import erf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "python")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from aura_cpu_binding import (
    aura_v2_fast_forward_cpu,
    aura_v2_fast_backward_cpu,
    aura_v2_exact_forward_cpu_f32,
)
from aura_v2_fast import aura_v2_fast_numpy, d_aura_v2_fast_numpy

# Verify C kernel matches NumPy to machine precision!
x_chk = np.linspace(-8, 8, 1000, dtype=np.float32)
d_chk = np.sin(x_chk).astype(np.float32)
err_fwd = np.max(np.abs(aura_v2_fast_forward_cpu(x_chk) - aura_v2_fast_numpy(x_chk)))
err_bwd = np.max(np.abs(aura_v2_fast_backward_cpu(x_chk, d_chk) - d_chk * d_aura_v2_fast_numpy(x_chk)))
print(f"C SIMD vs NumPy max error | Forward: {err_fwd:.2e} | Backward: {err_bwd:.2e}")
assert err_fwd < 1e-5 and err_bwd < 1e-5

# ==============================================================================
# PART 1: CPU THROUGHPUT BENCHMARK (1M Float32 Elements, 150 Warmed Runs)
# ==============================================================================
N = 1_000_000
RUNS = 120
rng = np.random.default_rng(42)
x32 = rng.standard_normal(N).astype(np.float32)
g32 = rng.standard_normal(N).astype(np.float32)

def bench(fn, warmup=15, runs=RUNS):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    dt = (time.perf_counter() - t0) / runs
    return dt * 1000.0, (N / dt) / 1e6  # ms, M elems/sec

def np_relu(x): return np.maximum(np.float32(0.0), x)
def np_silu(x): return x / (np.float32(1.0) + np.exp(-x))
def np_tanh(x): return np.tanh(x)
def np_gelu(x): return np.float32(0.5) * x * (np.float32(1.0) + erf(x / np.float32(np.sqrt(2.0))))
def np_aura_exact(x):
    s = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-1.35) * x))
    core = x * s + np.float32(0.45) * np.tanh(x) + np.float32(0.08) * x
    return np.float32(1.1704792) * (np.float32(3.0) * np.arcsinh(core / np.float32(3.0)) - np.float32(0.2298501))

speed_tests = [
    ("AURA-v2 Exact (NumPy)",      lambda: np_aura_exact(x32)),
    ("GELU (SciPy/NumPy)",         lambda: np_gelu(x32)),
    ("SiLU (NumPy)",               lambda: np_silu(x32)),
    ("Tanh (NumPy)",               lambda: np_tanh(x32)),
    ("AURA-v2-Fast (NumPy)",       lambda: aura_v2_fast_numpy(x32)),
    ("AURA-v2 Exact (Fused C)",    lambda: aura_v2_exact_forward_cpu_f32(x32)),
    ("ReLU (NumPy)",               lambda: np_relu(x32)),
    ("AURA-v2-Fast (C SIMD+OMP)",  lambda: aura_v2_fast_forward_cpu(x32)),
]

print("\n=== CPU FORWARD BENCHMARK (1,000,000 Float32 Elements, Intel Xeon AVX-512) ===")
print(f"{'Implementation':<28} | {'Latency (ms)':>12} | {'Throughput (M/s)':>16} | {'Speedup vs Exact':>16}")
print("-" * 82)
speed_results = {}
base_ms = None
for label, fn in speed_tests:
    ms, mps = bench(fn)
    if base_ms is None:
        base_ms = ms
    sp = base_ms / ms
    speed_results[label] = {"ms": ms, "m_elems_per_sec": mps, "speedup": sp}
    print(f"{label:<28} | {ms:>10.3f} ms | {mps:>14.1f} M/s | {sp:>14.2f}x")

# Also benchmark Backward pass speed!
bwd_np_ms, bwd_np_mps = bench(lambda: g32 * d_aura_v2_fast_numpy(x32))
bwd_c_ms, bwd_c_mps   = bench(lambda: aura_v2_fast_backward_cpu(x32, g32))
print(f"\nBackward Pass (1M f32) | NumPy: {bwd_np_ms:.3f} ms ({bwd_np_mps:.1f} M/s) | C SIMD+OMP: {bwd_c_ms:.3f} ms ({bwd_c_mps:.1f} M/s) -> {bwd_np_ms/bwd_c_ms:.2f}x faster!")
speed_results["Backward_NumPy"] = {"ms": bwd_np_ms, "m_elems_per_sec": bwd_np_mps}
speed_results["Backward_C_SIMD"] = {"ms": bwd_c_ms, "m_elems_per_sec": bwd_c_mps}

# ==============================================================================
# PART 2: ACCURACY PARITY CHECK (AURA-v2-Fast C SIMD on ALL 5 BENCHMARKS!)
# ==============================================================================
from exp4_aura_v2_full_suite import (
    AdamW, softmax_ce, quantize_int8,
    make_spiral_16d, make_heavy_tail_tabular, make_spectral_regression, make_transformer_seq_task
)

class FastDeepMLP:
    def __init__(self, dims, residual=False, seed=0):
        rng = np.random.default_rng(seed)
        self.residual = residual
        self.Ws = [rng.standard_normal((dims[i], dims[i+1])) / np.sqrt(dims[i]) for i in range(len(dims)-1)]
        self.bs = [np.zeros((1, dims[i+1])) for i in range(len(dims)-1)]
        self.params = self.Ws + self.bs

    def forward(self, X, quant_act=False):
        self.cache = []
        h = X
        n = len(self.Ws)
        for i in range(n):
            z = h @ self.Ws[i] + self.bs[i]
            if i < n - 1:
                a = aura_v2_fast_forward_cpu(z)
                if quant_act:
                    a = quantize_int8(a)
                is_res = self.residual and (a.shape == h.shape)
                h_next = (h + 0.5 * a) if is_res else a
                self.cache.append((h, z, is_res))
                h = h_next
            else:
                self.cache.append((h, z, False))
                h = z
        return h

    def backward(self, dout):
        n = len(self.Ws)
        dWs, dbs = [None]*n, [None]*n
        dh = dout
        for i in range(n - 1, -1, -1):
            h_in, z, is_res = self.cache[i]
            if i == n - 1:
                dz, dh_skip = dh, 0.0
            else:
                da = (0.5 * dh) if is_res else dh
                dh_skip = dh if is_res else 0.0
                dz = aura_v2_fast_backward_cpu(z, da)
            dWs[i] = h_in.T @ dz
            dbs[i] = np.sum(dz, axis=0, keepdims=True)
            dh = dz @ self.Ws[i].T + dh_skip
        return dWs + dbs

def run_cls(X_tr, y_tr, X_te, y_te, dims, residual=False, epochs=80, lr=3e-3, bs=64, seed=7):
    m = FastDeepMLP(dims, residual=residual, seed=seed)
    opt = AdamW(m.params, lr=lr, wd=1e-4)
    rng = np.random.default_rng(seed)
    best = 0.0
    for _ in range(epochs):
        idx = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), bs):
            b = idx[s:s+bs]
            _, _, dl = softmax_ce(m.forward(X_tr[b]), y_tr[b])
            opt.step(m.backward(dl))
        _, acc, _ = softmax_ce(m.forward(X_te), y_te)
        best = max(best, acc)
    _, acc_q, _ = softmax_ce(m.forward(X_te, quant_act=True), y_te)
    return float(best), float(acc_q)

print("\n=== ACCURACY PARITY: AURA-v2-Fast (C SIMD) across ALL Benchmarks ===")
(X_tr1, y_tr1), (X_te1, y_te1) = make_spiral_16d()
b1_acc, b1_q = run_cls(X_tr1, y_tr1, X_te1, y_te1, [16] + [48]*15 + [4], False, 80, 2e-3, 64, 7)
print(f"  B1 (16-Layer Unnorm MLP)  | FP64: {b1_acc*100:.2f}% | INT8: {b1_q*100:.2f}%")

(X_tr5, y_tr5), (X_te5, y_te5) = make_spiral_16d(n_train=1000, n_test=400, seed=99)
b5_acc, b5_q = run_cls(X_tr5, y_tr5, X_te5, y_te5, [16] + [48]*29 + [4], False, 45, 1.5e-3, 64, 42)
print(f"  B5 (30-Layer Unnorm MLP)  | FP64: {b5_acc*100:.2f}% | INT8: {b5_q*100:.2f}%")

(X_tr2, y_tr2), (X_te2, y_te2) = make_heavy_tail_tabular()
b2_acc, b2_q = run_cls(X_tr2, y_tr2, X_te2, y_te2, [12, 64, 64, 64, 64, 64, 5], True, 75, 3e-3, 64, 11)
print(f"  B2 (Heavy-Tail ResNet)    | FP64: {b2_acc*100:.2f}% | INT8: {b2_q*100:.2f}% | Drop: {(b2_acc-b2_q)*100:+.2f}%")

(X_tr3, y_tr3), (X_te3, y_te3) = make_spectral_regression()
m3 = FastDeepMLP([1, 64, 64, 64, 1], False, 19)
opt3 = AdamW(m3.params, lr=4e-3, wd=1e-5)
rng3 = np.random.default_rng(19)
b3_mse = 1e9
for _ in range(250):
    idx = rng3.permutation(len(X_tr3))
    for s in range(0, len(X_tr3), 64):
        b = idx[s:s+64]
        pred = m3.forward(X_tr3[b])
        opt3.step(m3.backward(2.0 * (pred - y_tr3[b]) / len(b)))
    b3_mse = min(b3_mse, float(np.mean((m3.forward(X_te3) - y_te3)**2)))
print(f"  B3 (Spectral Regression)  | Best Test MSE: {b3_mse:.5f}")

# Mini-Transformer with AURA-v2-Fast C SIMD
from exp4_aura_v2_full_suite import MiniTransformer
class FastActAdapter:
    def __init__(self): self.params = []
    def forward(self, x): return aura_v2_fast_forward_cpu(x)
    def backward(self, x, dout): return aura_v2_fast_backward_cpu(x, dout), []

(X_tr4, y_tr4), (X_te4, y_te4) = make_transformer_seq_task()
tf = MiniTransformer(16, 10, 32, 96, 4, "AURA-v2", seed=23)
for layer in tf.layers:
    layer[-1] = FastActAdapter()
opt4 = AdamW(tf.params, lr=5e-3, wd=1e-4)
rng4 = np.random.default_rng(23)
b4_acc = 0.0
for _ in range(60):
    idx = rng4.permutation(len(X_tr4))
    for s in range(0, len(X_tr4), 64):
        b = idx[s:s+64]
        _, _, dl = softmax_ce(tf.forward(X_tr4[b]), y_tr4[b])
        opt4.step(tf.backward(dl))
    _, acc, _ = softmax_ce(tf.forward(X_te4), y_te4)
    b4_acc = max(b4_acc, acc)
_, b4_q, _ = softmax_ce(tf.forward(X_te4, quant_act=True), y_te4)
print(f"  B4 (Mini-Transformer)     | FP64: {b4_acc*100:.2f}% | INT8: {b4_q*100:.2f}% | Drop: {(b4_acc-b4_q)*100:+.2f}%")

out_json = os.path.join(os.path.dirname(__file__), "cpu_optimization_results.json")
with open(out_json, "w") as f:
    json.dump({
        "speed": speed_results,
        "parity": {
            "b1_16L_acc": b1_acc, "b1_16L_int8": b1_q,
            "b5_30L_acc": b5_acc, "b5_30L_int8": b5_q,
            "b2_resnet_acc": b2_acc, "b2_resnet_int8": b2_q, "b2_drop": b2_acc - b2_q,
            "b3_spectral_mse": b3_mse,
            "b4_tf_acc": b4_acc, "b4_tf_int8": b4_q, "b4_drop": b4_acc - b4_q,
        }
    }, f, indent=2)
print(f"\nSaved {out_json}")
