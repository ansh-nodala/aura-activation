# AURA-v2 & AURA-v2-Fast

**Self-Normalizing, Outlier-Tamed Activation Functions with Zero-Division AVX-512/AVX2 LibTorch C++17 Execution**

[Technical Paper](https://www.google.com/search?q=./AURA_v2_Research_Paper.pdf)
[](#5-cpu-micro-architectural-optimization-and-libtorch-integration)
[](#7-installation-and-usage)
[License MIT](https://www.google.com/search?q=./LICENSE)

[Abstract](#1-abstract) | [Root-Cause Diagnostics](#2-root-cause-diagnostics-of-existing-activations) | [Mathematical Formulation](#3-first-principles-derivation-and-mathematical-formulation) | [Iterative Design](#4-iterative-modifications-and-ablation-lessons) | [CPU and LibTorch Engineering](#5-cpu-micro-architectural-optimization-and-libtorch-integration) | [Benchmarks](#6-experimental-benchmarks) | [Installation](#7-installation-and-usage) | [Citation](#10-citation)

---

## 1. Abstract

Neural network activation functions remain constrained by an unresolved trade-off across normalization-free deep signal propagation, heavy-tailed outlier suppression, spectral expressivity, and hardware efficiency. Through a systematic diagnostic audit of nine standard and modern activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `SiLU`, `Mish`, `SELU`, and `SwiGLU`), we isolate five coupled root causes of failure: (1) positive mean-variance drift causing deep unnormalized signal collapse, (2) dying or exponentially vanishing left-tail gradients, (3) unbounded linear or quadratic outlier amplification that degrades INT8 quantization (reaching a `322.3x` crest factor in `SwiGLU`), (4) low-pass spectral bias on high-frequency signals, and (5) transcendental compute overhead on CPUs.

Starting from first principles, we derive **AURA-v2** (*Adaptive Unit-variance Rational-Asinh*), fusing asymmetric selective gating, odd cubic spectral curvature, an anti-dying linear floor, sub-linear $\mathrm{arcsinh}$ tail compression, and exact Gaussian self-normalization with $\mathbb{E}[f(x)] = 0$, $\mathrm{Var}[f(x)] = 1$, and $\chi_1 = 1.131$. We further introduce **AURA-v2-Fast**, a zero-transcendental algebraic reformulation integrated directly into PyTorch's native LibTorch/ATen C++17 dispatcher (`TORCH_LIBRARY`) using zero-division AVX-512 and AVX2 hardware `rsqrt` Newton-Raphson SIMD kernels. Across five controlled benchmarks, **AURA-v2** achieves `100.0%` accuracy in 30-layer unnormalized MLPs where `GELU` and `SiLU` collapse to `25.0%`, reduces heavy-tail INT8 quantization MSE by `31x-55x`, lowers spectral regression MSE by `15x-18x` relative to `ReLU`/`SELU`, and yields the smallest Mini-Transformer INT8 accuracy drop (`-3.50%` vs. `SwiGLU` at `-7.25%`). On Intel Xeon AVX-512 hardware, **AURA-v2-Fast** processes 1,000,000 FP32 elements in `0.239 ms` out-of-place (`0.211 ms` in-place; `4.74 billion elements/sec`), surpassing NumPy `ReLU` (`0.408 ms`) with zero accuracy degradation.

---

## 2. Root-Cause Diagnostics of Existing Activations

To diagnose why no single activation generalizes cleanly across depth, quantization, and frequency regimes, we evaluated nine baseline activations under three controlled measurements:

1. **Gaussian Moments** for $x \sim \mathcal{N}(0, 1)$ with $N = 200{,}000$: mean shift, output variance, dead-neuron fraction where $|f'(x)| < 10^{-2}$, and left-tail gradient at $x = -5$.
2. **Heavy-Tail Outlier Stress Test** for Student-t inputs ($\mathrm{df} = 3$): Crest Factor $\max|y| / \mathrm{RMS}(y)$ and symmetric per-tensor INT8 relative quantization MSE.
3. **30-Layer Unnormalized Signal Propagation** (width 128, LeCun initialization, zero BatchNorm/LayerNorm/skip connections): final activation standard deviation (`30L Std`), pairwise batch cosine similarity (`30L Cos`, where `1.0` indicates complete rank collapse), and backward gradient norm ratio (`30L Grad`).

| Activation | Mean | Var | Dead % | $f'(-5)$ | Crest (HT) | INT8 Rel-MSE | 30L Std | 30L Cos | 30L Grad Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ReLU` | `+0.399` | `0.344` | `50.1%` | `0.00000` | `67.9x` | `1.19e-02` | `0.0000` | `0.953` | `1.92e-05` |
| `LeakyReLU` | `+0.395` | `0.347` | `0.0%` | `0.01000` | `67.9x` | `1.20e-02` | `0.0000` | `0.954` | `2.16e-05` |
| `Sigmoid` | `+0.500` | `0.043` | `0.0%` | `0.00665` | `1.8x` | `1.66e-05` | `0.1181` | `1.000` | `1.45e-19` |
| `Tanh` | `-0.001` | `0.395` | `0.3%` | `0.00018` | `1.5x` | `1.10e-05` | `0.1372` | `-0.002` | `1.61e-01` |
| `GELU` | `+0.283` | `0.349` | `1.5%` | `-0.00001` | `69.6x` | `1.72e-02` | `0.0000` | `0.249` | `1.97e-09` |
| `SiLU` | `+0.207` | `0.316` | `1.6%` | `-0.02655` | `72.1x` | `2.92e-02` | `0.0000` | `0.172` | `1.40e-09` |
| `Mish` | `+0.241` | `0.398` | `1.5%` | `-0.02675` | `69.0x` | `3.06e-02` | `0.0000` | `0.186` | `3.17e-07` |
| `SELU` | `-0.001` | `1.005` | `0.0%` | `0.01185` | `58.6x` | `1.83e-02` | `1.0318` | `0.009` | `3.00e+00` |
| `SwiGLU-1D` | `+0.500` | `0.928` | `1.1%` | `0.09927` | `322.3x` | `1.76e-02` | `NaN` | `NaN` | `NaN` |
| **`AURA-v2`** | **`-0.000`** | **`1.005`** | **`0.0%`** | **`0.08258`** | **`10.7x`** | **`5.57e-04`** | **`1.0190`** | **`0.043`** | **`6.49e+00`** |

### Summary of Five Identified Bottlenecks

1. **Mean-Variance Drift and Deep Collapse**: `ReLU`, `GELU`, `SiLU`, and `Mish` shift means positively (`+0.21` to `+0.40`) and shrink variance by `60%-68%` per layer, causing 30-layer unnormalized outputs to collapse to `0.0000` and gradients to vanish to $10^{-9}$.
2. **Boundness vs. Vanishing-Gradient Trilemma**: Bounded functions (`Tanh`, `Sigmoid`) prevent outlier spikes but saturate exponentially ($f'(-5) = 0.00018$ for `Tanh`). Unbounded functions preserve positive-tail gradients but amplify outliers.
3. **Massive Activations in Gated Quadratic Blocks**: Consistent with mechanistic studies of pre-norm Transformers, `SwiGLU` acts as a directional quadratic amplifier, producing a `322.3x` heavy-tail crest factor and numerical divergence (`NaN`) without aggressive normalization.
4. **Dying and Soft-Dying Left Tails**: `ReLU` kills `50.1%` of Gaussian inputs; `GELU` decays exponentially to `-0.00001` at $x = -5$.
5. **Gaussian Poincare Gradient Criticality Limit**: For any smooth unit-variance activation with $\mathrm{Var}[f(x)] = 1$ and Hermite expansion $f(x) = \sum_{k=1}^{\infty} c_k H_k(x)$ under $x \sim \mathcal{N}(0, 1)$, the Gaussian Poincare inequality mandates:

```math
\chi_1 \equiv \mathbb{E}\left[f'(x)^2\right] = 1 + \sum_{k=2}^{\infty} (k - 1) c_k^2 \ge 1
```

Minimizing excess high-order Hermite energy keeps $\chi_1$ near `1.0` (near-isometric gradient flow) while preserving quadratic ($c_2$, gating) and cubic ($c_3$, spectral) expressivity.

---

## 3. First-Principles Derivation and Mathematical Formulation

### 3.1 Base Sub-Linear Compression Mechanism

Between bounded $O(1)$ saturation and unbounded $O(x)$ linear explosion lies **sub-linear compression**. The soft-compression map:

```math
\psi_\tau(z) = \tau \cdot \mathrm{arcsinh}\left(\frac{z}{\tau}\right)
```

acts as a near-identity in the core operating zone $|z| \le 2.5$, compresses extreme outliers logarithmically ($\psi_3(100) \approx 12.6$), and maintains a strictly polynomial non-vanishing derivative:

```math
\psi'_\tau(z) = \frac{1}{\sqrt{1 + (z / \tau)^2}} = O\left(|z|^{-1}\right)
```

### 3.2 Exact `AURA-v2` (Reference Transcendental Form)

Combining asymmetric selective gating $x \cdot \sigma(\beta x)$, odd cubic spectral curvature $c \cdot \tanh(x)$, and an anti-dying linear floor $\alpha x$ inside $\psi_\tau$ with exact zero-mean unit-variance calibration yields **AURA-v2**:

```math
\mathrm{core}(x) = x \cdot \sigma(\beta x) + c \cdot \tanh(x) + \alpha x
```

```math
\mathrm{AURA\text{-}v2}(x) = \gamma \left(\tau \cdot \mathrm{arcsinh}\left(\frac{\mathrm{core}(x)}{\tau}\right) - \mu\right)
```

**Calibrated Constants** (exact $\mathbb{E}[f(x)] = 0$, $\mathrm{Var}[f(x)] = 1$, $\chi_1 = 1.1310$ for $x \sim \mathcal{N}(0, 1)$):
- $\tau = 3.0$, $\beta = 1.35$, $c = 0.45$, $\alpha = 0.08$
- $\mu = 0.2298501$, $\gamma = 1.1704792$

**Exact Analytical Derivative:**

```math
\frac{d\,\mathrm{AURA\text{-}v2}(x)}{dx} = \gamma \cdot \frac{\sigma(\beta x) + \beta x \cdot \sigma(\beta x)\left(1 - \sigma(\beta x)\right) + c\left(1 - \tanh^2(x)\right) + \alpha}{\sqrt{1 + \left(\mathrm{core}(x) / \tau\right)^2}}
```

### 3.3 Adaptive Per-Layer Variant (`AURA-v2-Adapt`)

Promotes $(\beta_l, c_l)$ to learnable scalars per layer (adding $2L$ total parameters, $< 0.01\%$ overhead), initialized at $(1.35, 0.45)$ and clamped to $\beta_l \in [0.2, 5.0]$ and $c_l \in [-1.0, 2.5]$. This allows early layers to emphasize odd spectral curvature $c$ while deeper layers emphasize selective feature gating $\beta$.

---

## 4. Iterative Modifications and Ablation Lessons

The final formulation was reached through explicit failure analysis of earlier prototypes:

1. **Prototype v1 (`AURA-v1`, rejected)**: Used an algebraic Swish core with a heavy linear leak ($\alpha = 0.25$). Empirical testing showed that $\alpha = 0.25$ over-linearized the activation, diluting selective gating and lowering residual classification accuracy relative to `SiLU`.
2. **Fixed Spectral Perturbation (`AURA-Wave`, rejected)**: Added a non-learnable Gaussian-windowed sinusoid $\eta \sin(\omega u) e^{-u^2 / 4}$. This raised $\chi_1$ to `1.24` and degraded spectral regression MSE (`0.01800` vs. `0.00226` for `Tanh`) due to fixed oscillatory jitter.
3. **Hybrid Synthesis (`AURA-v2`, adopted)**: Reducing the anti-dying floor to $\alpha = 0.08$ and replacing fixed sinusoids with smooth odd cubic curvature $c \cdot \tanh(x)$ preserved crisp gating while improving spectral MSE by nearly `5x` over `AURA-Wave`.

---

## 5. CPU Micro-Architectural Optimization and LibTorch Integration

In eager Python execution, exact `AURA-v2` invokes three expensive transcendental operations (`exp`, `tanh`, `arcsinh`) and allocates eight temporary arrays per pass (`7.094 ms` per 1M FP32 elements). To achieve ReLU-class CPU throughput without accuracy degradation, we engineered **AURA-v2-Fast** across two levels.

### 5.1 Level 1: Shared-Radical Zero-Transcendental Algebra (`AURA-v2-Fast`)

Setting $\beta_f = 1.0$ allows a single radical $r = (1 + x^2)^{-1/2}$ to compute both an algebraic hyperbolic tangent $t = x \cdot r$ and an algebraic sigmoid $s = (1 + t) / 2$. Replacing $\tau \cdot \mathrm{arcsinh}(z / \tau)$ with the smooth algebraic fourth-root damper $z (1 + (z / \tau)^2)^{-1/4}$ eliminates every transcendental call:

```math
r = \frac{1}{\sqrt{1 + x^2}}, \qquad t = x \cdot r, \qquad \mathrm{core}(x) = (0.5 + \alpha) x + (0.5 x + c) t
```

```math
z = \frac{\mathrm{core}(x)}{\tau}, \qquad q = 1 + z^2, \qquad w^{-1} = \sqrt{\frac{1}{\sqrt{q}}}, \qquad \mathrm{AURA\text{-}v2\text{-}Fast}(x) = \gamma \left(\mathrm{core}(x) \cdot w^{-1} - \mu\right)
```

**Exact Analytical Backward Pass:**

```math
\frac{d\,\mathrm{AURA\text{-}v2\text{-}Fast}(x)}{dx} = \gamma \cdot \frac{(1 + 0.5 z^2) w^{-1}}{q} \cdot \left((0.5 + \alpha) + 0.5 t + (0.5 x + c) r^3\right)
```

**Calibrated Constants**: $\tau = 3.0$, $c = 0.55$, $\alpha = 0.08$, $\mu = 0.2502216915$, $\gamma = 1.1494823228$, $\chi_1 = 1.1498$, $f'(-5) = 0.0799$, Heavy-Tail INT8 MSE $= 1.07 \times 10^{-3}$.

### 5.2 Level 2: Zero-Division AVX-512/AVX2 SIMD and Native ATen Dispatcher

Implemented in `AURA_v2_LibTorch_CPP/include/aura_simd_core.hpp` and `csrc/aura_torch_ops.cpp`:

- **Zero Floating-Point Divisions (`vdivps`)**: Uses hardware `_mm512_rsqrt14_ps` (AVX-512, 16x FP32) or `_mm256_rsqrt_ps` (AVX2, 8x FP32) followed by one Newton-Raphson step $\mathrm{rsqrt}_{\mathrm{NR}}(a) = 0.5 r_0 (3 - a r_0^2)$, achieving full 23-bit IEEE-754 float32 precision (`1.91e-06` max forward error, `5.96e-07` max backward error). Using the identity $w^{-1} = \sqrt{1 / \sqrt{q}}$ converts the final division into a fused multiply-subtract (`vfmsub213ps`), and backward uses $q^{-1} = (1 / \sqrt{q})^2$.
- **PyTorch Native Thread Pool (`at::parallel_for`)**: Dispatches chunks of `at::internal::GRAIN_SIZE = 32768` through ATen's native thread pool, respecting `torch.set_num_threads()` without OpenMP thread oversubscription.
- **Full Dispatcher Registration**: Registers `aura_ops::aura_v2_fast`, `aura_ops::aura_v2_fast_` (true in-place inference halving memory traffic), and `aura_ops::aura_v2_fast_backward` across `CPU`, `Autograd`, and `Meta` (`FakeTensor`) keys for full compatibility with `torch.compile`, `torch.export`, and pure C++ LibTorch.
- **Mixed-Precision Support (`FP32`, `FP64`, `BF16`, `FP16`)**: Low-precision `BF16`/`FP16` tensors are processed in 256-float L1-cache-resident stack tiles widened to FP32 SIMD registers, preventing underflow/overflow with zero heap allocations.

---

## 6. Experimental Benchmarks

### 6.1 Multi-Architecture Accuracy and Quantization Benchmarks



All models were trained end-to-end using exact analytical backpropagation and AdamW under fixed deterministic seeds:

- **B1 (30-Layer Unnormalized MLP)**: 30 layers, width 48, no BatchNorm/LayerNorm/skip connections, 16D 4-class interleaved spirals.
- **B2 (16-Layer Unnormalized MLP)**: 16 layers, same 16D 4-class spiral task, evaluated in FP64 and post-training symmetric INT8 activation quantization.
- **B3 (Heavy-Tail Outlier ResNet)**: 6-layer Residual MLP on a 5-class non-linear manifold with injected heavy-tail outlier features.
- **B4 (High-Frequency Spectral Regression)**: Multi-scale modulated chirp $\sin(3x) + 0.6\cos(9x) + 0.35\sin(19x)\cos(4x)$.
- **B5 (Mini-Transformer)**: 2-layer Pre-RMSNorm Self-Attention + FFN Transformer on associative key-value retrieval and modular parity (`SwiGLU` matched for parameter count).

| Activation | B1: 30L MLP Test Acc | B2: 16L MLP (FP64 / INT8) | B3: Outlier ResNet FP64 (INT8 Drop) | B4: Spectral MSE (Lower Better) | B5: Transformer (FP64 / INT8) | B5: INT8 Drop (Lower Better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ReLU` | `99.50%` | `99.25% / 99.25%` | `69.33% (-2.33%)` | `0.05713` | `49.50% / 44.50%` | `-5.00%` |
| `LeakyReLU` | — | `99.00% / 98.50%` | `70.00% (-5.50%)` | `0.03870` | — | — |
| `Tanh` | `99.50%` | `100.0% / 99.75%` | `69.17% (-0.83%)` | **`0.00226`** | `50.00% / 43.25%` | `-6.75%` |
| `GELU` | `25.00%` | `99.75% / 99.50%` | `71.17% (-4.67%)` | `0.00647` | `49.25% / 44.50%` | `-4.75%` |
| `SiLU` | `25.00%` | `99.75% / 99.25%` | **`71.83%`** `(-1.33%)` | `0.00850` | `51.75% / 46.00%` | `-5.75%` |
| `Mish` | — | `100.0% / 99.25%` | `71.17% (-0.83%)` | `0.00567` | — | — |
| `SELU` | `99.75%` | `99.75% / 99.75%` | `71.17% (-2.50%)` | `0.05519` | **`53.50%`** `/ 48.25%` | `-5.25%` |
| `SwiGLU` (matched) | — | — | — | — | `49.50% / 42.25%` | `-7.25%` |
| **`AURA-v2`** | **`100.00%`** | **`100.0%`** `/ 98.75%` | `70.17%` **`(-0.83%)`** | `0.00365` | `50.75% / 47.25%` | **`-3.50%`** |
| **`AURA-v2-Adapt`** | — | `99.75% /` **`99.75%`** | `70.00% (-1.50%)` | `0.00317` | `50.25% / 46.50%` | `-3.75%` |
| **`AURA-v2-Fast (C)`** | `99.75%` | **`100.0% / 99.75%`** | `70.17% (-1.67%)` | `0.00429` | `52.75% /` **`48.50%`** | `-4.25%` |

### 6.2 CPU Throughput and Latency Benchmark



Measured on Intel Xeon 6985P-C (2 vCPUs, AVX-512), 1,000,000 FP32 elements, averaged across 120-200 warmed iterations:

| Implementation | Execution Path | Latency | Throughput | Speedup vs Exact |
| :--- | :--- | ---: | ---: | ---: |
| `GELU` (SciPy/NumPy) | Transcendental `erf` | `11.183 ms` | `89.4 M/s` | `0.63x` |
| `AURA-v2 Exact` (NumPy) | Unfused `exp + tanh + asinh` | `7.094 ms` | `141.0 M/s` | `1.00x` |
| `SiLU` (NumPy) | Unfused `exp` | `1.890 ms` | `529.1 M/s` | `3.75x` |
| `AURA-v2-Fast` (C99 ctypes) | Fused C + OpenMP (with `div`) | `1.505 ms` | `664.7 M/s` | `4.72x` |
| `ReLU` (NumPy) | Vectorized `max(0, x)` | `0.408 ms` | `2,448.6 M/s` | `17.37x` |
| **`AURA-v2-Fast` (C++17 AVX-512)** | **Zero-Div `rsqrt_nr` Out-of-Place** | **`0.239 ms`** | **`4,191.9 M/s`** | **`29.68x`** |
| **`AURA-v2-Fast` (C++17 AVX-512)** | **Zero-Div `rsqrt_nr` In-Place** | **`0.211 ms`** | **`4,740.5 M/s`** | **`33.62x`** |
| **`AURA-v2-Fast` Backward (C++17)** | **Zero-Div Fused SIMD Backward** | **`0.347 ms`** | **`2,877.7 M/s`** | **`66.88x` vs NumPy** |

---

## 7. Installation and Usage

### 7.1 Python PyTorch Native C++17 Extension

```bash
git clone https://github.com/ansh-nodala/aura-activation.git
cd aura-activation/AURA_v2_LibTorch_CPP
pip install --no-build-isolation .
python3 tests/test_pytorch_extension.py
```

```python
import torch
import torch.nn as nn
from aura_torch import AURAv2Fast, aura_v2_fast, replace_activations

# Direct drop-in module (supports FP32, FP64, BF16, FP16, torch.compile)
model = nn.Sequential(
    nn.Linear(256, 512),
    AURAv2Fast(inplace=False),
    nn.Linear(512, 10),
)

# One-line conversion of existing PyTorch / HuggingFace models
swapped_layers = replace_activations(model, inplace=False)
```

### 7.2 Pure C++ LibTorch Build (No Python Dependency)

```bash
cd aura-activation/AURA_v2_LibTorch_CPP
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
cmake --build . --config Release -j
./libtorch_cpp_demo
```

```cpp
// Invoking the registered ATen dispatcher operator in pure C++
static auto aura_op = c10::Dispatcher::singleton()
    .findSchemaOrThrow("aura_ops::aura_v2_fast", "")
    .typed<at::Tensor(const at::Tensor&)>();
at::Tensor y = aura_op.call(x);
```

### 7.3 Standalone C99 SIMD Kernel and Benchmark Reproduction

```bash
cd aura-activation/AURA_v2_CPU_Optimized/src/c_cpu
make
cd ../../benchmarks
python3 bench_cpu_speed_and_parity.py
```

---

## 8. Repository Structure

```text
aura-activation/
├── README.md                                  # Technical documentation and research overview
├── AURA_v2_Research_Paper.pdf                 # 7-page preprint paper with embedded vector figures
├── AURA_v2_CPU_Optimized/                     # Diagnostic research, C99 SIMD kernel, and benchmarks
│   ├── README.md
│   ├── docs/
│   │   └── FORMULAS_AND_MATH.md               # Derivations, constants, and Poincare proofs
│   ├── src/
│   │   ├── c_cpu/
│   │   │   ├── aura_cpu_kernel.c              # Fused C99 SIMD + OpenMP kernels (FP32 / FP64)
│   │   │   ├── Makefile
│   │   │   └── libaura_cpu.so                 # Compiled x86_64 AVX-512 shared library
│   │   └── python/
│   │       ├── aura_v2.py                     # Exact AURA-v2 and AURAv2Adaptive (NumPy + PyTorch)
│   │       ├── aura_v2_fast.py                # Algebraic AURA-v2-Fast (NumPy + PyTorch)
│   │       └── aura_cpu_binding.py            # Zero-copy ctypes bridge
│   ├── benchmarks/
│   │   ├── bench_cpu_speed_and_parity.py      # Reproducible throughput and 5-benchmark parity suite
│   │   ├── benchmark_results_v2.json          # Raw baseline and AURA-v2 measurements
│   │   └── cpu_optimization_results.json      # Raw CPU speed and parity measurements
│   └── figures/
│       ├── aura_research_results_vector.pdf   # Lossless 6-panel Vector PDF
│       ├── aura_research_4k_ultra_crisp.png   # 4K UHD (3840x2160) 6-panel figure
│       ├── aura_cpu_optimization_vector.pdf   # Lossless CPU optimization Vector PDF
│       └── aura_cpu_optimization_4k.png       # 4K UHD (3840x2160) CPU optimization figure
└── AURA_v2_LibTorch_CPP/                      # Production PyTorch / LibTorch C++17 extension
    ├── README.md
    ├── setup.py                               # Python CppExtension build script
    ├── CMakeLists.txt                         # Pure C++ LibTorch CMake build script
    ├── include/
    │   └── aura_simd_core.hpp                 # Header-only zero-div AVX-512 / AVX2+FMA / NEON core
    ├── csrc/
    │   └── aura_torch_ops.cpp                 # TORCH_LIBRARY (CPU, Autograd, Meta) + BF16/FP16 tiles
    ├── aura_torch/
    │   ├── __init__.py
    │   └── nn.py                              # AURAv2Fast nn.Module, functional API, model swapper
    ├── examples/
    │   └── libtorch_cpp_demo.cpp              # Standalone pure C++ LibTorch training & inference demo
    └── tests/
        ├── test_simd_core.cpp                 # Standalone C++17 SIMD accuracy & throughput verifier
        └── test_pytorch_extension.py          # PyTorch gradcheck, BF16/FP16, torch.compile suite
```

---

## 9. Limitations and Future Roadmap

- **Scale Validation**: Current benchmarks validate architectures up to 30-layer MLPs and 2-layer Pre-RMSNorm Transformers in a controlled CPU environment. Large-scale multi-GPU pre-training (1B-7B LLMs and ASR/Vision backbones) remains to be benchmarked.
- **Specialized Extremes**: Hard-bounded `Tanh` retains a slight edge on purely 1D oscillatory regression (`0.00226` vs. `0.00317`), while `SELU` edged out FP64 Transformer accuracy (`53.50%` vs. `52.75%`) prior to INT8 quantization where `AURA-v2-Fast` led (`48.50%`).
- **Next Milestone (GPU Backend)**: Fused CUDA C++ and Triton GPU kernels (`TORCH_LIBRARY_IMPL(aura_ops, CUDA, m)`) utilizing hardware `__frsqrt_rn` intrinsics, alongside **AURA-GLU** as an outlier-safe replacement for `SwiGLU` in quantized language models.

---

## 10. Citation

The complete technical report is available in [AURA\_v2\_Research\_Paper.pdf](https://www.google.com/search?q=./AURA_v2_Research_Paper.pdf). If you use this work in research or production systems, please cite:

```bibtex
@misc{raj2026aurav2,
  author       = {Ansh Raj},
  title        = {AURA-v2 \& AURA-v2-Fast: Resolving Signal Collapse, Massive-Activation Quantization Failure, and Spectral Bias via Self-Normalizing Sub-Linear Activations and Zero-Division SIMD Execution},
  year         = {2026},
  month        = {December},
  url          = {https://github.com/ansh-nodala/aura-activation}
}
```

---

## 11. Author and Contact

- **Author**: Ansh Raj
- **Email**: [anshraj0000000001@gmail.com](mailto:anshraj0000000001@gmail.com)
- **Portfolio**: [https://anshstudios.pages.dev/portfolio](https://anshstudios.pages.dev/portfolio)
- **GitHub**: [https://github.com/ansh-nodala](https://github.com/ansh-nodala)
- **Source Code**: [https://github.com/ansh-nodala/aura-activation](https://github.com/ansh-nodala/aura-activation)
