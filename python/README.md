# AURA-v2 and AURA-v2-Fast CPU research implementation

This directory contains the NumPy/PyTorch reference code, the C99 shared-library kernel, benchmarks, and research figures.

## Requirements

- Python 3.9+
- NumPy
- GCC/Clang with OpenMP support for the native kernel
- Optional PyTorch for the `AURAv2Fast` module

No package installation step is required for the NumPy implementation. Run commands from the repository root or use the paths below.

## Folder layout

```text
python/
├── README.md
├── src/
│   ├── c_cpu/
│   │   ├── Makefile
│   │   ├── aura_cpu_kernel.c
│   │   └── libaura_cpu.so
│   └── python/
│       ├── aura_v2.py
│       ├── aura_v2_fast.py
│       └── aura_cpu_binding.py
├── benchmarks/
├── docs/
└── figures/
```

## NumPy-only usage

From the repository root:

```bash
python3 -m pip install numpy
python3 - <<'PY'
import sys
import numpy as np

sys.path.insert(0, "python/src/python")
from aura_v2_fast import aura_v2_fast_numpy

x = np.random.randn(1_000_000).astype(np.float32)
y = aura_v2_fast_numpy(x)
print(y.mean(), y.std())
PY
```

To use the exact implementation:

```python
import sys
sys.path.insert(0, "python/src/python")

from aura_v2 import aura_v2_numpy
```

## Build the native C99 kernel

Linux:

```bash
cd python/src/c_cpu
make clean
make
```

This creates `libaura_cpu.so` next to `aura_cpu_kernel.c`.

macOS:

```bash
cd python/src/c_cpu
make clean
make CC=clang
```

If the build reports missing OpenMP headers or flags, install a GCC toolchain that provides OpenMP or use the NumPy fallback. The committed `.so` file is Linux/ELF-specific and should not be copied to macOS or Windows.

Windows: the Makefile produces `.so` and is not a native Windows build. Use the `cpp-impl` PyTorch extension or the NumPy fallback.

## Run native NumPy/ctypes code

After building `libaura_cpu.so`, run from the repository root:

```bash
python3 - <<'PY'
import sys
import numpy as np

sys.path.insert(0, "python/src/python")
from aura_cpu_binding import HAS_NATIVE_CPU_KERNEL, aura_v2_fast_forward_cpu

x = np.random.randn(1_000_000).astype(np.float32)
y = aura_v2_fast_forward_cpu(x)
print("native kernel:", HAS_NATIVE_CPU_KERNEL)
print("mean:", y.mean(), "std:", y.std())
PY
```

When `libaura_cpu.so` is absent or cannot load, `aura_cpu_binding.py` falls back to NumPy.

## PyTorch usage

Install PyTorch only if it is needed:

```bash
python3 -m pip install torch
```

Run from the repository root:

```python
import sys
import torch

sys.path.insert(0, "python/src/python")
from aura_v2_fast import AURAv2Fast

activation = AURAv2Fast(use_native_cpu=True)
x = torch.randn(1000, dtype=torch.float32)
y = activation(x)
y.sum().backward()
```

The module uses the C99 kernel on CPU only when `libaura_cpu.so` exists and the tensor is float32 or float64. Otherwise it uses the algebraic PyTorch implementation.

## Run benchmarks

```bash
cd python/src/c_cpu
make clean
make

cd ../../
python3 -m pip install numpy torch
python3 benchmarks/bench_cpu_speed_and_parity.py
```

The benchmark result JSON files are records of prior runs, not a substitute for rebuilding and testing on the target machine.
