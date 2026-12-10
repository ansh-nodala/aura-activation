# AURA-v2-Fast: Native PyTorch/LibTorch C++17 Extension

This directory builds the native `aura_torch` PyTorch package. It is a separate build target from the standalone C99 kernel in `../python`.

## Requirements

- Python 3.9 or newer
- PyTorch matching the Python environment
- NumPy
- GCC/Clang or Microsoft Visual C++
- `setuptools`, `wheel`, and `ninja` (optional but recommended)
- CMake 3.18+ only for the standalone LibTorch build

## Folder layout

```text
cpp-impl/
├── setup.py                         # Python CppExtension build/install script
├── CMakeLists.txt                   # Standalone C++ LibTorch build
├── aura_torch/                      # Python package wrapper
├── csrc/                            # PyTorch ATen and autograd registrations
├── include/                         # SIMD implementation
├── examples/libtorch_cpp_demo.cpp   # Standalone C++ demo
└── tests/test_pytorch_extension.py  # Verification suite
```

## Option 1: Build and install the PyTorch extension

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install numpy torch
python -m pip install --no-build-isolation ./cpp-impl
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install numpy torch
python -m pip install --no-build-isolation .\cpp-impl
```

Then return to this directory and run the tests:

```bash
cd cpp-impl
python tests/test_pytorch_extension.py
```

A successful test run prints `Native LibTorch C++ SIMD Extension Loaded: True`.

## Usage

```python
import torch
from aura_torch import AURAv2Fast, aura_v2_fast, replace_activations

x = torch.randn(32, 128)
y = aura_v2_fast(x, inplace=False)

model = torch.nn.Sequential(
    torch.nn.Linear(128, 256),
    AURAv2Fast(inplace=False),
    torch.nn.Linear(256, 10),
)

replace_activations(model, inplace=True)
```

## Option 2: Standalone C++ LibTorch build

First install or download a LibTorch build and verify it with the same Python PyTorch package where possible:

```bash
python -c "import torch; print(torch.utils.cmake_prefix_path)"
```

Linux/macOS:

```bash
cd cpp-impl
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

./build/libtorch_cpp_demo
```

Windows:

```powershell
cd cpp-impl
$TorchPrefix = python -c "import torch; print(torch.utils.cmake_prefix_path)"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$TorchPrefix"
cmake --build build --config Release --parallel
.\build\Release\libtorch_cpp_demo.exe
```

## Direct C++ dispatcher example

```cpp
static auto aura_op = c10::Dispatcher::singleton()
    .findSchemaOrThrow("aura_ops::aura_v2_fast", "")
    .typed<at::Tensor(const at::Tensor&)>();

at::Tensor y = aura_op.call(x);
```

## Rebuilding after source changes

```bash
python -m pip uninstall -y aura_torch
python -m pip install --no-build-isolation --force-reinstall ./
python tests/test_pytorch_extension.py
```

## Common build failures

- **Torch not found:** pass the exact prefix printed by `torch.utils.cmake_prefix_path` to CMake.
- **Python headers missing:** install Python development headers or use the active Conda/venv environment.
- **Compiler mismatch:** use the compiler supported by your PyTorch or Visual Studio installation.
- **ABI mismatch:** rebuild with the same PyTorch release and operating system; do not mix PyTorch CPU/CUDA and LibTorch binaries from unrelated releases.
- **Windows build failure:** install Desktop development with C++ in Visual Studio Build Tools and run CMake from the x64 Developer Command Prompt.
