/*
 * AURA-v2-Fast: Native LibTorch / PyTorch ATen C++17 Extension
 * ============================================================
 * Production-grade integration with PyTorch's C++ Dispatcher:
 *   - TORCH_LIBRARY(aura_ops, m) schemas
 *   - TORCH_LIBRARY_IMPL(aura_ops, CPU, m)      -> Zero-div AVX-512/AVX2/NEON + at::parallel_for
 *   - TORCH_LIBRARY_IMPL(aura_ops, Autograd, m) -> torch::autograd::Function (inference fast-path)
 *   - TORCH_LIBRARY_IMPL(aura_ops, Meta, m)     -> FakeTensor support for torch.compile / torch.export
 *
 * Supported dtypes on CPU: Float32, Float64, BFloat16, Float16
 *   (BF16/FP16 use L1-cache-resident 256-float stack micro-tiles -> FP32 SIMD math -> cast back)
 */

#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <array>
#include "../include/aura_simd_core.hpp"

namespace aura_torch {

constexpr int64_t GRAIN_SIZE = at::internal::GRAIN_SIZE; // 32768 elements
constexpr int64_t LP_TILE    = 256;                      // Stack tile for BF16/FP16 -> FP32 SIMD

// -------------------- LOW-PRECISION (BF16 / FP16) TILED SIMD HELPERS --------------------

template <typename T>
inline void forward_chunk_lowp(const T* x, T* y, int64_t n) {
    alignas(64) std::array<float, LP_TILE> in_buf;
    alignas(64) std::array<float, LP_TILE> out_buf;
    for (int64_t i = 0; i < n; i += LP_TILE) {
        const int64_t cnt = std::min<int64_t>(LP_TILE, n - i);
        for (int64_t k = 0; k < cnt; ++k) in_buf[k] = static_cast<float>(x[i + k]);
        aura::detail::forward_chunk_f32(in_buf.data(), out_buf.data(), cnt);
        for (int64_t k = 0; k < cnt; ++k) y[i + k] = static_cast<T>(out_buf[k]);
    }
}

template <typename T>
inline void backward_chunk_lowp(const T* x, const T* dout, T* dx, int64_t n) {
    alignas(64) std::array<float, LP_TILE> x_buf;
    alignas(64) std::array<float, LP_TILE> do_buf;
    alignas(64) std::array<float, LP_TILE> dx_buf;
    for (int64_t i = 0; i < n; i += LP_TILE) {
        const int64_t cnt = std::min<int64_t>(LP_TILE, n - i);
        for (int64_t k = 0; k < cnt; ++k) {
            x_buf[k]  = static_cast<float>(x[i + k]);
            do_buf[k] = static_cast<float>(dout[i + k]);
        }
        aura::detail::backward_chunk_f32(x_buf.data(), do_buf.data(), dx_buf.data(), cnt);
        for (int64_t k = 0; k < cnt; ++k) dx[i + k] = static_cast<T>(dx_buf[k]);
    }
}

// -------------------- CPU KERNELS (OUT-OF-PLACE, IN-PLACE, BACKWARD) --------------------

at::Tensor aura_v2_fast_cpu(const at::Tensor& input) {
    TORCH_CHECK(input.device().is_cpu(), "aura_v2_fast_cpu: expected CPU tensor");
    auto x = input.contiguous();
    auto y = at::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) return y;

    switch (x.scalar_type()) {
        case at::kFloat: {
            const float* xp = x.data_ptr<float>();
            float* yp       = y.data_ptr<float>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::forward_chunk_f32(xp + begin, yp + begin, end - begin);
            });
            break;
        }
        case at::kDouble: {
            const double* xp = x.data_ptr<double>();
            double* yp       = y.data_ptr<double>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::forward_chunk_f64(xp + begin, yp + begin, end - begin);
            });
            break;
        }
        case at::kBFloat16: {
            const at::BFloat16* xp = x.data_ptr<at::BFloat16>();
            at::BFloat16* yp       = y.data_ptr<at::BFloat16>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                forward_chunk_lowp<at::BFloat16>(xp + begin, yp + begin, end - begin);
            });
            break;
        }
        case at::kHalf: {
            const at::Half* xp = x.data_ptr<at::Half>();
            at::Half* yp       = y.data_ptr<at::Half>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                forward_chunk_lowp<at::Half>(xp + begin, yp + begin, end - begin);
            });
            break;
        }
        default:
            TORCH_CHECK(false, "aura_v2_fast_cpu: unsupported dtype ", x.scalar_type(),
                        " (supported: float32, float64, bfloat16, float16)");
    }
    return y;
}

at::Tensor& aura_v2_fast_inplace_cpu(at::Tensor& self) {
    TORCH_CHECK(self.device().is_cpu(), "aura_v2_fast_inplace_cpu: expected CPU tensor");
    if (!self.is_contiguous()) {
        // Safe fallback for non-contiguous views
        self.copy_(aura_v2_fast_cpu(self));
        return self;
    }
    const int64_t n = self.numel();
    if (n == 0) return self;

    switch (self.scalar_type()) {
        case at::kFloat: {
            float* p = self.data_ptr<float>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::forward_chunk_f32(p + begin, p + begin, end - begin);
            });
            break;
        }
        case at::kDouble: {
            double* p = self.data_ptr<double>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::forward_chunk_f64(p + begin, p + begin, end - begin);
            });
            break;
        }
        case at::kBFloat16: {
            at::BFloat16* p = self.data_ptr<at::BFloat16>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                forward_chunk_lowp<at::BFloat16>(p + begin, p + begin, end - begin);
            });
            break;
        }
        case at::kHalf: {
            at::Half* p = self.data_ptr<at::Half>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                forward_chunk_lowp<at::Half>(p + begin, p + begin, end - begin);
            });
            break;
        }
        default:
            TORCH_CHECK(false, "aura_v2_fast_inplace_cpu: unsupported dtype ", self.scalar_type());
    }
    return self;
}

at::Tensor aura_v2_fast_backward_cpu(const at::Tensor& grad_output, const at::Tensor& input) {
    TORCH_CHECK(input.device().is_cpu() && grad_output.device().is_cpu(),
                "aura_v2_fast_backward_cpu: expected CPU tensors");
    auto x  = input.contiguous();
    auto go = grad_output.contiguous();
    TORCH_CHECK(x.sizes() == go.sizes(), "aura_v2_fast_backward_cpu: shape mismatch");
    TORCH_CHECK(x.scalar_type() == go.scalar_type(), "aura_v2_fast_backward_cpu: dtype mismatch");

    auto dx = at::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) return dx;

    switch (x.scalar_type()) {
        case at::kFloat: {
            const float* xp  = x.data_ptr<float>();
            const float* gop = go.data_ptr<float>();
            float* dxp       = dx.data_ptr<float>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::backward_chunk_f32(xp + begin, gop + begin, dxp + begin, end - begin);
            });
            break;
        }
        case at::kDouble: {
            const double* xp  = x.data_ptr<double>();
            const double* gop = go.data_ptr<double>();
            double* dxp       = dx.data_ptr<double>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                aura::detail::backward_chunk_f64(xp + begin, gop + begin, dxp + begin, end - begin);
            });
            break;
        }
        case at::kBFloat16: {
            const at::BFloat16* xp  = x.data_ptr<at::BFloat16>();
            const at::BFloat16* gop = go.data_ptr<at::BFloat16>();
            at::BFloat16* dxp       = dx.data_ptr<at::BFloat16>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                backward_chunk_lowp<at::BFloat16>(xp + begin, gop + begin, dxp + begin, end - begin);
            });
            break;
        }
        case at::kHalf: {
            const at::Half* xp  = x.data_ptr<at::Half>();
            const at::Half* gop = go.data_ptr<at::Half>();
            at::Half* dxp       = dx.data_ptr<at::Half>();
            at::parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                backward_chunk_lowp<at::Half>(xp + begin, gop + begin, dxp + begin, end - begin);
            });
            break;
        }
        default:
            TORCH_CHECK(false, "aura_v2_fast_backward_cpu: unsupported dtype ", x.scalar_type());
    }
    return dx;
}

// -------------------- META (FAKETENSOR) KERNELS FOR torch.compile / torch.export --------------------

at::Tensor aura_v2_fast_meta(const at::Tensor& input) {
    return at::empty_like(input);
}

at::Tensor& aura_v2_fast_inplace_meta(at::Tensor& self) {
    return self;
}

at::Tensor aura_v2_fast_backward_meta(const at::Tensor& grad_output, const at::Tensor& input) {
    return at::empty_like(input);
}

// -------------------- AUTOGRAD INTEGRATION --------------------

class AuraV2FastFunction : public torch::autograd::Function<AuraV2FastFunction> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& input) {
        at::AutoDispatchBelowADInplaceOrView guard;
        static auto op = c10::Dispatcher::singleton()
            .findSchemaOrThrow("aura_ops::aura_v2_fast", "")
            .typed<at::Tensor(const at::Tensor&)>();
        if (input.requires_grad()) {
            ctx->save_for_backward({input});
        }
        return op.call(input);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        static auto bwd_op = c10::Dispatcher::singleton()
            .findSchemaOrThrow("aura_ops::aura_v2_fast_backward", "")
            .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
        return {bwd_op.call(grad_outputs[0], saved[0])};
    }
};

at::Tensor aura_v2_fast_autograd(const at::Tensor& input) {
    return AuraV2FastFunction::apply(input);
}

// -------------------- PYTORCH DISPATCHER REGISTRATION --------------------

TORCH_LIBRARY(aura_ops, m) {
    m.def("aura_v2_fast(Tensor input) -> Tensor");
    m.def("aura_v2_fast_(Tensor(a!) self) -> Tensor(a!)");
    m.def("aura_v2_fast_backward(Tensor grad_output, Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(aura_ops, CPU, m) {
    m.impl("aura_v2_fast",          &aura_v2_fast_cpu);
    m.impl("aura_v2_fast_",         &aura_v2_fast_inplace_cpu);
    m.impl("aura_v2_fast_backward", &aura_v2_fast_backward_cpu);
}

TORCH_LIBRARY_IMPL(aura_ops, Autograd, m) {
    m.impl("aura_v2_fast", &aura_v2_fast_autograd);
}

TORCH_LIBRARY_IMPL(aura_ops, Meta, m) {
    m.impl("aura_v2_fast",          &aura_v2_fast_meta);
    m.impl("aura_v2_fast_",         &aura_v2_fast_inplace_meta);
    m.impl("aura_v2_fast_backward", &aura_v2_fast_backward_meta);
}

} // namespace aura_torch

#ifdef AURA_BUILD_PYTHON_EXT
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "AURA-v2-Fast Native LibTorch/ATen CPU SIMD Extension";
    m.def("forward",  &aura_torch::aura_v2_fast_cpu,          "AURA-v2-Fast CPU Forward");
    m.def("inplace",  &aura_torch::aura_v2_fast_inplace_cpu,  "AURA-v2-Fast CPU In-Place Forward");
    m.def("backward", &aura_torch::aura_v2_fast_backward_cpu, "AURA-v2-Fast CPU Backward");
}
#endif
