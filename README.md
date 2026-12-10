# AURA-v2 & AURA-v2-Fast

**Self-normalizing, outlier-tolerant activation functions with a CPU-optimized C++/LibTorch implementation.**

AURA-v2 is the reference activation. AURA-v2-Fast is an algebraic approximation designed for faster CPU execution. This repository contains:

- a pure-Python/NumPy research implementation;
- a C99 shared library for NumPy and Python CPU use;
- a native PyTorch C++/LibTorch extension;
- a standalone C++17 LibTorch demo;
- benchmarks and the accompanying research paper.

## Repository layout

```text
.
├── README.md
├── AURA_v2_Research_Paper.pdf
├── python/
│   ├── README.md
│   ├── src/python/
│   ├── src/c_cpu/
│   ├── benchmarks/
│   └── docs/
└── cpp-impl/
    ├── README.md
    ├── setup.py
    ├── CMakeLists.txt
    ├── csrc/
    ├── include/
    ├── aura_torch/
    ├── examples/
    └── tests/
```

## Prerequisites

| Component | Linux | macOS | Windows |
|---|---|---|---|
| Git | `git` | Xcode Command Line Tools | Git for Windows |
| C/C++ compiler | GCC or Clang | Apple Clang | Visual Studio Build Tools with C++ |
| Python | 3.9+ | 3.9+ | 3.9+ |
| NumPy | Required | Required | Required |
| PyTorch | Required for `cpp-impl` | Required for `cpp-impl` | Required for `cpp-impl` |
| CMake | 3.18+ for LibTorch build | 3.18+ for LibTorch build | 3.18+ for LibTorch build |

## Recommended setup: PyTorch C++ extension

Create a virtual environment and install PyTorch plus the build prerequisites:

```bash
git clone https://github.com/ansh-nodala/aura-activation.git
cd aura-activation
python3 -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip setuptools wheel
python -m pip install numpy torch
```

Build and install the native extension from the repository root:

```bash
python -m pip install --no-build-isolation ./cpp-impl
```

Run the verification suite:

```bash
cd cpp-impl
python tests/test_pytorch_extension.py
```

Basic usage:

```python
import torch
from aura_torch import AURAv2Fast, aura_v2_fast

activation = AURAv2Fast(inplace=False)
x = torch.randn(32, 128)
y = aura_v2_fast(x, inplace=False)
```

The native C++ extension is optional. If it cannot be compiled, import the package implementation and check `_HAS_CPP_EXT`; pure-Python and PyTorch fallback behavior may still be available depending on the module used.

## Standalone C99 CPU kernel

This option only provides the NumPy/ctypes CPU kernel. It does not install the `aura_torch` package.

Linux with GCC:

```bash
git clone https://github.com/ansh-nodala/aura-activation.git
cd aura-activation/python/src/c_cpu
make clean
make

cd ../../
python3 -m pip install numpy
python3 benchmarks/bench_cpu_speed_and_parity.py
```

macOS requires a GCC/Clang toolchain and OpenMP support. The Makefile expects GCC; if `gcc` is Apple Clang without OpenMP, install a suitable GCC via Homebrew or use the pure-Python fallback.

Windows is not supported by `libaura_cpu.so` in its current form. Use the native Python PyTorch extension or the NumPy fallback instead.

## Standalone C++/LibTorch build

Install a matching C++ build of PyTorch and locate its CMake prefix:

```bash
python -c "import torch; print(torch.utils.cmake_prefix_path)"
```

Then configure and build:

```bash
cd aura-activation/cpp-impl
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Run the demo:

```bash
# Linux/macOS
./build/libtorch_cpp_demo

# Windows
.\build\Release\libtorch_cpp_demo.exe
```

Do not copy a demo LibTorch package across operating systems or Python/PyTorch versions. The C++ LibTorch and Python PyTorch binaries must be ABI-compatible.

## Troubleshooting

- **Compiler cannot find Python or PyTorch headers:** activate the same virtual environment used to install PyTorch and rebuild.
- **`ninja` missing:** `python -m pip install ninja`.
- **No C++ compiler:** install GCC/Clang or Microsoft C++ Build Tools.
- **CMake cannot find Torch:** pass `-DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"`.
- **CPU feature or AVX build errors:** do not use `-march=native` artifacts on a different machine; rebuild on the target machine.
- **`libaura_cpu.so` not loaded:** verify that `python/src/c_cpu/libaura_cpu.so` exists and was compiled for the same operating system and architecture.

## Verify a source checkout

```bash
python -m pip install numpy torch
make -C python/src/c_cpu clean all
python -m pip install --no-build-isolation ./cpp-impl
python cpp-impl/tests/test_pytorch_extension.py
```

For implementation details, see `python/README.md` and `cpp-impl/README.md`.
