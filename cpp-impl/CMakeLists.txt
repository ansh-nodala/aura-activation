cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(aura_libtorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# 1. Shared LibTorch Operator Library (loadable via torch.ops.load_library or linked in C++)
add_library(aura_torch_cpp SHARED csrc/aura_torch_ops.cpp)
target_include_directories(aura_torch_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aura_torch_cpp PUBLIC "${TORCH_LIBRARIES}")

if(MSVC)
    target_compile_options(aura_torch_cpp PRIVATE /O2 /arch:AVX2 /fp:fast)
else()
    target_compile_options(aura_torch_cpp PRIVATE -O3 -march=native -ffast-math -funroll-loops)
endif()

# 2. Pure C++ LibTorch Demo Executable (zero Python dependency!)
add_executable(libtorch_cpp_demo examples/libtorch_cpp_demo.cpp)
target_link_libraries(libtorch_cpp_demo PRIVATE aura_torch_cpp "${TORCH_LIBRARIES}")
