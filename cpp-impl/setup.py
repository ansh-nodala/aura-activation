import os
import sys
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension

this_dir = os.path.dirname(os.path.abspath(__file__))

if sys.platform == "win32":
    cxx_flags = ["/O2", "/arch:AVX2", "/fp:fast", "/std:c++17", "/DAURA_BUILD_PYTHON_EXT"]
else:
    cxx_flags = [
        "-O3",
        "-march=native",
        "-ffast-math",
        "-funroll-loops",
        "-std=c++17",
        "-DAURA_BUILD_PYTHON_EXT",
    ]

setup(
    name="aura_torch",
    version="2.0.0",
    description="AURA-v2-Fast: Zero-Division AVX-512/AVX2 LibTorch C++ Activation Extension",
    packages=find_packages(),
    ext_modules=[
        CppExtension(
            name="aura_torch._C",
            sources=["csrc/aura_torch_ops.cpp"],
            include_dirs=[os.path.join(this_dir, "include")],
            extra_compile_args={"cxx": cxx_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)
