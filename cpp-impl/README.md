# AURA-v2-Fast: Native LibTorch / PyTorch ATen C++17 Extension

Production-grade C++17 integration of **AURA-v2-Fast** directly into PyTorch's ATen C++ Dispatcher (`TORCH_LIBRARY`), supporting **Python PyTorch**, **`torch.compile` / `torch.export`**, and **pure C++ LibTorch** (no Python required).

## Micro-Architectural CPU Optimizations

1. **Zero Transcendentals**: Eliminates `exp`, `tanh`, `log`, and `asinh` completely using shared-radical algebra ($r = 1/\sqrt{1+x^2}$).
2. **Zero Floating-Point Divisions (`vdivps`) in FP32**: Uses hardware `_mm512_rsqrt14_ps` (AVX-512) / `_mm256_rsqrt_ps` (AVX2) + 1 Newton-Raphson refinement step (`< 2e-6` max error) and the identity $1/\sqrt{\sqrt{q}} = \sqrt{1/\sqrt{q}}$.
3. **PyTorch Native Thread Pool (`at::parallel_for`)**: Uses `at::internal::GRAIN_SIZE = 32768` so it respects `torch.set_num_threads()` with zero OpenMP thread-pool oversubscription.
4. **Full Dtype Support (`FP32`, `FP64`, `BF16`, `FP16`)**: `BF16`/`FP16` use 256-float L1-cache-resident stack tiles widened to FP32 SIMD registers (zero heap allocations, AMP-grade accuracy).
5. **True In-Place Inference (`aura_ops::aura_v2_fast_`)**: Halves memory traffic during inference (`x == y`).
6. **`Meta` (`FakeTensor`) + `Autograd` Registration**: Full compatibility with `torch.compile`, `torch.export`, and `torch.autograd.gradcheck`.

## Verified Hardware Benchmark (Intel Xeon AVX-512, 1,000,000 Float32)

| Kernel | Latency | Throughput | Max Error vs Scalar |
| :--- | ---: | ---: | ---: |
| **Forward (Out-of-Place, AVX-512 Zero-Div)** | **`0.239 ms`** | **`4,191.9 M elems/s`** | `1.91e-06` |
| **Forward (In-Place `x == y`, AVX-512)** | **`0.211 ms`** | **`4,740.5 M elems/s`** | `0.00e+00` |
| **Backward (Fused Zero-Div AVX-512)** | **`0.347 ms`** | **`2,877.7 M elems/s`** | `5.96e-07` |

*(For reference on the same CPU: NumPy ReLU = `0.408 ms`, NumPy SiLU = `1.890 ms`, SciPy GELU = `11.183 ms`.)*

## Folder Structure

```text
AURA_v2_LibTorch_CPP/
├── README.md                        # Architecture & build guide
├── setup.py                         # Python PyTorch CppExtension build script
├── CMakeLists.txt                   # Pure C++ LibTorch build script
├── include/
│   └── aura_simd_core.hpp           # Header-only zero-div AVX-512 / AVX2+FMA / NEON SIMD engine
├── csrc/
│   └── aura_torch_ops.cpp           # TORCH_LIBRARY (CPU, Autograd, Meta) + FP32/FP64/BF16/FP16
├── aura_torch/
│   ├── __init__.py                  # Package exports
│   └── nn.py                        # AURAv2Fast nn.Module, functional API & 1-line model swapper
├── examples/
│   └── libtorch_cpp_demo.cpp        # Standalone pure C++ LibTorch training + inference demo
└── tests/
    ├── test_simd_core.cpp           # Standalone C++17 SIMD accuracy & speed verifier
    └── test_pytorch_extension.py    # PyTorch gradcheck, BF16/FP16, torch.compile & speed suite
```

## Build & Usage

### Option 1: Python PyTorch (Linux / Windows / macOS / Kaggle)
```bash
cd AURA_v2_LibTorch_CPP
pip install --no-build-isolation .
python3 tests/test_pytorch_extension.py
```

```python
import torch
from aura_torch import AURAv2Fast, replace_activations

# Drop-in module
act = AURAv2Fast(inplace=False)

# Or swap every ReLU/GELU/SiLU in any PyTorch / HuggingFace / Whisper model in 1 line:
num_swapped = replace_activations(my_model)
```

### Option 2: Pure C++ LibTorch (Zero Python)
```bash
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
cmake --build . --config Release -j
./libtorch_cpp_demo
```
