#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <omp.h>
#include "../include/aura_simd_core.hpp"

int main() {
    const int64_t N = 1'000'000;
    std::vector<float> x(N), y(N), y_ref(N), dout(N), dx(N), dx_ref(N);
    for (int64_t i = 0; i < N; ++i) {
        float v = -8.0f + 16.0f * (static_cast<float>(i) / static_cast<float>(N));
        x[i] = v;
        dout[i] = std::sin(v);
        y_ref[i] = aura::detail::forward_scalar_f32(v);
        dx_ref[i] = aura::detail::backward_scalar_f32(v, dout[i]);
    }

    // 1. Accuracy check: Zero-Division AVX-512 vs Exact Scalar
    aura::detail::forward_chunk_f32(x.data(), y.data(), N);
    aura::detail::backward_chunk_f32(x.data(), dout.data(), dx.data(), N);

    float max_fwd_err = 0.0f, max_bwd_err = 0.0f;
    for (int64_t i = 0; i < N; ++i) {
        max_fwd_err = std::max(max_fwd_err, std::fabs(y[i] - y_ref[i]));
        max_bwd_err = std::max(max_bwd_err, std::fabs(dx[i] - dx_ref[i]));
    }
    std::printf("[VERIFY] Zero-Div AVX-512 vs Scalar | Max Fwd Err: %.2e | Max Bwd Err: %.2e\n",
                max_fwd_err, max_bwd_err);
    if (max_fwd_err > 2e-6f || max_bwd_err > 2e-6f) {
        std::printf("FAILED accuracy check!\n");
        return 1;
    }

    // 2. In-place verification (x == y)
    std::vector<float> x_ip = x;
    aura::detail::forward_chunk_f32(x_ip.data(), x_ip.data(), N);
    float max_ip_err = 0.0f;
    for (int64_t i = 0; i < N; ++i) max_ip_err = std::max(max_ip_err, std::fabs(x_ip[i] - y[i]));
    std::printf("[VERIFY] In-Place Forward (x == y)  | Max Err: %.2e\n", max_ip_err);
    if (max_ip_err > 0.0f) return 1;

    // 3. Throughput Benchmark (Out-of-place Forward, In-Place Forward, Backward) with OpenMP grain=32768
    const int RUNS = 200;
    const int64_t GRAIN = 32768;

    auto bench = [&](auto fn) {
        for (int w = 0; w < 20; ++w) fn();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < RUNS; ++r) fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / RUNS;
    };

    double ms_fwd = bench([&]() {
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < N; b += GRAIN) {
            int64_t len = std::min(GRAIN, N - b);
            aura::detail::forward_chunk_f32(x.data() + b, y.data() + b, len);
        }
    });

    double ms_ip = bench([&]() {
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < N; b += GRAIN) {
            int64_t len = std::min(GRAIN, N - b);
            aura::detail::forward_chunk_f32(x_ip.data() + b, x_ip.data() + b, len);
        }
    });

    double ms_bwd = bench([&]() {
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < N; b += GRAIN) {
            int64_t len = std::min(GRAIN, N - b);
            aura::detail::backward_chunk_f32(x.data() + b, dout.data() + b, dx.data() + b, len);
        }
    });

    std::printf("\n=== ZERO-DIVISION AVX-512 C++17 KERNEL BENCHMARK (1,000,000 Float32) ===\n");
    std::printf("  Forward (Out-of-Place): %.3f ms  (%.1f M elems/sec)\n", ms_fwd, (N / (ms_fwd / 1000.0)) / 1e6);
    std::printf("  Forward (In-Place)    : %.3f ms  (%.1f M elems/sec)\n", ms_ip,  (N / (ms_ip  / 1000.0)) / 1e6);
    std::printf("  Backward (Fused SIMD) : %.3f ms  (%.1f M elems/sec)\n", ms_bwd, (N / (ms_bwd / 1000.0)) / 1e6);
    return 0;
}
