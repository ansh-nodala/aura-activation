/*
 * AURA-v2-Fast: Fused SIMD + OpenMP CPU Kernel (C99)
 * ==================================================
 * Zero transcendental functions (no exp, tanh, log, arcsinh).
 * Uses only +, -, *, /, sqrtf -> auto-vectorizes cleanly to AVX2 / AVX-512 / NEON
 * with FMA and single-pass L1-cache-resident memory access (zero temporary buffers).
 *
 * Formula (AURA-v2-Fast):
 *   r    = 1 / sqrt(1 + x^2)
 *   t    = x * r
 *   core = (0.5 + ALPHA) * x + (0.5 * x + C_ODD) * t
 *   z2   = (core / TAU)^2
 *   q    = 1 + z2
 *   w    = sqrt(sqrt(q))
 *   y    = GAMMA * (core / w - MU)
 *
 * Calibrated for x ~ N(0, 1): E[y] = 0, Var[y] = 1, chi1 = 1.1498
 */

#include <math.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define AURA_F_TAU     3.0
#define AURA_F_INV_TAU (1.0 / 3.0)
#define AURA_F_C_ODD   0.55
#define AURA_F_ALPHA   0.08
#define AURA_F_HALF_A  0.58
#define AURA_F_MU      0.2502216915
#define AURA_F_GAMMA   1.1494823228

/* OpenMP threshold: avoid thread-spawn overhead on small tensors */
#define OMP_MIN_ELEMS  32768

/* -------------------- FLOAT32 KERNELS (AVX-512: 16x wide) -------------------- */

void aura_v2_fast_forward_f32(const float* __restrict__ x,
                              float* __restrict__ y,
                              size_t n) {
    const float inv_tau = (float)AURA_F_INV_TAU;
    const float c_odd   = (float)AURA_F_C_ODD;
    const float half_a  = (float)AURA_F_HALF_A;
    const float mu      = (float)AURA_F_MU;
    const float gamma   = (float)AURA_F_GAMMA;

    #pragma omp parallel for simd schedule(static) if(n >= OMP_MIN_ELEMS)
    for (size_t i = 0; i < n; ++i) {
        float xi   = x[i];
        float r    = 1.0f / sqrtf(1.0f + xi * xi);
        float t    = xi * r;
        float core = half_a * xi + (0.5f * xi + c_odd) * t;
        float z    = core * inv_tau;
        float q    = 1.0f + z * z;
        float w    = sqrtf(sqrtf(q));
        y[i]       = gamma * (core / w - mu);
    }
}

void aura_v2_fast_backward_f32(const float* __restrict__ x,
                               const float* __restrict__ dout,
                               float* __restrict__ dx,
                               size_t n) {
    const float inv_tau = (float)AURA_F_INV_TAU;
    const float c_odd   = (float)AURA_F_C_ODD;
    const float half_a  = (float)AURA_F_HALF_A;
    const float gamma   = (float)AURA_F_GAMMA;

    #pragma omp parallel for simd schedule(static) if(n >= OMP_MIN_ELEMS)
    for (size_t i = 0; i < n; ++i) {
        float xi    = x[i];
        float r2    = 1.0f / (1.0f + xi * xi);
        float r     = sqrtf(r2);
        float t     = xi * r;
        float core  = half_a * xi + (0.5f * xi + c_odd) * t;
        float dcore = half_a + 0.5f * t + (0.5f * xi + c_odd) * (r * r2);
        float z     = core * inv_tau;
        float z2    = z * z;
        float q     = 1.0f + z2;
        float w     = sqrtf(sqrtf(q));
        float dpsi  = (1.0f + 0.5f * z2) / (w * q);
        dx[i]       = dout[i] * (gamma * dpsi * dcore);
    }
}

/* -------------------- FLOAT64 KERNELS (AVX-512: 8x wide) -------------------- */

void aura_v2_fast_forward_f64(const double* __restrict__ x,
                              double* __restrict__ y,
                              size_t n) {
    const double inv_tau = AURA_F_INV_TAU;
    const double c_odd   = AURA_F_C_ODD;
    const double half_a  = AURA_F_HALF_A;
    const double mu      = AURA_F_MU;
    const double gamma   = AURA_F_GAMMA;

    #pragma omp parallel for simd schedule(static) if(n >= OMP_MIN_ELEMS)
    for (size_t i = 0; i < n; ++i) {
        double xi   = x[i];
        double r    = 1.0 / sqrt(1.0 + xi * xi);
        double t    = xi * r;
        double core = half_a * xi + (0.5 * xi + c_odd) * t;
        double z    = core * inv_tau;
        double q    = 1.0 + z * z;
        double w    = sqrt(sqrt(q));
        y[i]        = gamma * (core / w - mu);
    }
}

void aura_v2_fast_backward_f64(const double* __restrict__ x,
                               const double* __restrict__ dout,
                               double* __restrict__ dx,
                               size_t n) {
    const double inv_tau = AURA_F_INV_TAU;
    const double c_odd   = AURA_F_C_ODD;
    const double half_a  = AURA_F_HALF_A;
    const double gamma   = AURA_F_GAMMA;

    #pragma omp parallel for simd schedule(static) if(n >= OMP_MIN_ELEMS)
    for (size_t i = 0; i < n; ++i) {
        double xi    = x[i];
        double r2    = 1.0 / (1.0 + xi * xi);
        double r     = sqrt(r2);
        double t     = xi * r;
        double core  = half_a * xi + (0.5 * xi + c_odd) * t;
        double dcore = half_a + 0.5 * t + (0.5 * xi + c_odd) * (r * r2);
        double z     = core * inv_tau;
        double z2    = z * z;
        double q     = 1.0 + z2;
        double w     = sqrt(sqrt(q));
        double dpsi  = (1.0 + 0.5 * z2) / (w * q);
        dx[i]        = dout[i] * (gamma * dpsi * dcore);
    }
}

/* -------------------- EXACT AURA-v2 FUSED C KERNEL (F32) -------------------- */

void aura_v2_exact_forward_f32(const float* __restrict__ x,
                               float* __restrict__ y,
                               size_t n) {
    const float tau   = 3.0f;
    const float inv_t = 1.0f / 3.0f;
    const float beta  = 1.35f;
    const float c_odd = 0.45f;
    const float alpha = 0.08f;
    const float mu    = 0.2298501f;
    const float gamma = 1.1704792f;

    #pragma omp parallel for schedule(static) if(n >= OMP_MIN_ELEMS)
    for (size_t i = 0; i < n; ++i) {
        float xi   = x[i];
        float s    = 1.0f / (1.0f + expf(-beta * xi));
        float core = xi * s + c_odd * tanhf(xi) + alpha * xi;
        y[i]       = gamma * (tau * asinhf(core * inv_t) - mu);
    }
}
