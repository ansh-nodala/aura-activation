#include <torch/torch.h>
#include <iostream>
#include <chrono>

// Pure C++ LibTorch wrapper calling our registered TORCH_LIBRARY dispatcher op!
struct AURAv2FastImpl : torch::nn::Module {
    bool inplace;
    explicit AURAv2FastImpl(bool inplace_ = false) : inplace(inplace_) {}

    torch::Tensor forward(torch::Tensor x) {
        if (inplace && !x.requires_grad()) {
            static auto op_ip = c10::Dispatcher::singleton()
                .findSchemaOrThrow("aura_ops::aura_v2_fast_", "")
                .typed<at::Tensor&(at::Tensor&)>();
            return op_ip.call(x);
        }
        static auto op = c10::Dispatcher::singleton()
            .findSchemaOrThrow("aura_ops::aura_v2_fast", "")
            .typed<at::Tensor(const at::Tensor&)>();
        return op.call(x);
    }
};
TORCH_MODULE(AURAv2Fast);

int main() {
    torch::manual_seed(42);
    // 1. Build a 4-layer MLP in pure C++ LibTorch using AURAv2Fast
    torch::nn::Sequential net(
        torch::nn::Linear(64, 128), AURAv2Fast(),
        torch::nn::Linear(128, 128), AURAv2Fast(),
        torch::nn::Linear(128, 4)
    );
    torch::optim::AdamW opt(net->parameters(), torch::optim::AdamWOptions(3e-3));

    auto x = torch::randn({64, 64});
    auto y = torch::randint(0, 4, {64});

    for (int step = 0; step < 5; ++step) {
        opt.zero_grad();
        auto loss = torch::nn::functional::cross_entropy(net->forward(x), y);
        loss.backward();
        opt.step();
        std::cout << "Step " << step << " | Loss: " << loss.item<float>() << "\n";
    }

    // 2. Benchmark 1M Float32 In-Place Inference Throughput in pure C++
    auto big = torch::randn({1000000}, torch::kFloat32);
    AURAv2Fast act(/*inplace=*/true);
    {
        torch::NoGradGuard no_grad;
        for (int w = 0; w < 20; ++w) act->forward(big);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 200; ++r) act->forward(big);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 200.0;
        std::cout << "LibTorch C++ In-Place (1M f32): " << ms << " ms\n";
    }
    return 0;
}
