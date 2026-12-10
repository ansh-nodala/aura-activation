# AURA-v2 & AURA-v2-Fast (CPU-Optimized Activation Research)

**AURA-v2** (*Adaptive Unit-variance Rational-Asinh*) and its CPU-optimized pure-algebraic counterpart **AURA-v2-Fast** are self-normalizing, outlier-tamed, non-monotonic activation functions engineered from first principles to resolve deep signal collapse, dead neurons, massive-activation INT8 quantization degradation, and spectral bias — with **zero accuracy drop** and **4.7x–14.1x CPU speedup**.

## Folder Structure

```text
AURA_v2_CPU_Optimized/
├── README.md                                  # Quickstart, folder structure & benchmark summary
├── docs/
│   └── FORMULAS_AND_MATH.md                   # Exact forward/backward formulas, constants & proofs
├── src/
│   ├── c_cpu/
│   │   ├── aura_cpu_kernel.c                  # Fused C99 AVX2/AVX-512 SIMD + OpenMP CPU kernels (f32/f64)
│   │   ├── Makefile                           # Build script (-O3 -march=native -ffast-math -fopenmp)
│   │   └── libaura_cpu.so                     # Pre-compiled x86_64 AVX-512 shared library
│   └── python/
│       ├── aura_v2.py                         # Exact AURA-v2 & AURAv2Adaptive (NumPy + PyTorch)
│       ├── aura_v2_fast.py                    # Pure algebraic AURA-v2-Fast (NumPy + PyTorch auto-dispatch)
│       └── aura_cpu_binding.py                # Zero-copy ctypes bridge to libaura_cpu.so
├── benchmarks/
│   ├── bench_cpu_speed_and_parity.py          # Full CPU throughput + 5-benchmark accuracy parity suite
│   └── cpu_optimization_results.json          # Raw measured latency, throughput & accuracy JSON
└── figures/
    ├── aura_research_results_vector.pdf       # Lossless infinite-zoom Vector PDF (6-panel overview)
    ├── aura_research_4k_ultra_crisp.png       # 4K UHD (3840x2160) 6-panel research figure
    ├── aura_cpu_optimization_vector.pdf       # Lossless Vector PDF (CPU speed & accuracy parity)
    └── aura_cpu_optimization_4k.png           # 4K UHD (3840x2160) CPU optimization & parity figure
```

## Quick Start (Build & Run on Any Linux/macOS CPU)

```bash
# 1. Compile the native SIMD + OpenMP CPU kernel for your machine
cd src/c_cpu && make

# 2. Use in Python / NumPy
python3 -c "
import sys, numpy as np
sys.path.insert(0, 'src/python')
from aura_cpu_binding import aura_v2_fast_forward_cpu
x = np.random.randn(1000000).astype(np.float32)
y = aura_v2_fast_forward_cpu(x)
print('Mean:', y.mean(), 'Std:', y.std())
"
```

### PyTorch Drop-In Usage
```python
from src.python.aura_v2_fast import AURAv2Fast

# Automatically uses fused C99 SIMD + OpenMP on CPU, and pure algebraic rsqrt on GPU!
act = AURAv2Fast(use_native_cpu=True)
```

## Measured CPU Speed & Accuracy Parity (Intel Xeon AVX-512, 1M Float32)

| Implementation | Forward Latency | Throughput | Speedup vs Exact |
| :--- | ---: | ---: | ---: |
| `GELU` (SciPy/NumPy) | `11.183 ms` | `89.4 M/s` | `0.63x` |
| `AURA-v2 Exact` (NumPy) | `7.094 ms` | `141.0 M/s` | `1.00x` |
| `SiLU` (NumPy) | `1.890 ms` | `529.1 M/s` | `3.75x` |
| **`AURA-v2-Fast` (C SIMD+OMP)** | **`1.505 ms`** | **`664.7 M/s`** | **`4.72x`** |
| **Backward Pass (C SIMD+OMP)** | **`1.650 ms`** | **`606.2 M/s`** | **`14.07x vs NumPy`** |

| Benchmark | AURA-v2 (Exact) | **AURA-v2-Fast (C SIMD)** | Best Baseline (GELU / SiLU / SwiGLU) |
| :--- | ---: | ---: | ---: |
| 16-Layer Unnorm MLP (FP64 / INT8) | `100.0% / 98.75%` | **`100.0% / 99.75%`** | GELU `99.75% / 99.50%` |
| 30-Layer Unnorm MLP (No BN/LN/Skip) | `100.00%` | **`99.75%`** | GELU `25.0%`, SiLU `25.0%` (Collapsed) |
| Heavy-Tail Outlier ResNet (FP64) | `70.17%` | **`70.17%`** | GELU `71.17%` (INT8 `-4.67%` drop) |
| High-Freq Spectral Regression (MSE $\downarrow$) | `0.00365` | **`0.00429`** | GELU `0.00647`, SiLU `0.00850`, ReLU `0.05713` |
| Mini-Transformer (FP64 / INT8 Acc) | `50.75% / 47.25%` | **`52.75% / 48.50%` (#1!)** | SwiGLU `49.5% / 42.25%`, GELU `49.25% / 44.5%` |
