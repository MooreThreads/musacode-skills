#include <cuda_runtime.h>

#include <limits>
#include <string>

#include "fixture.hpp"

namespace {

constexpr int threads = 128;
constexpr int logical_group = 32;

void check(cudaError_t status, const char* expr) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expr, cudaGetErrorString(status));
        std::exit(2);
    }
}
#define CUDA_CHECK(expr) check((expr), #expr)

__global__ void bias_relu(const float* x, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(x[i] - 0.125f, 0.0f);
}

__global__ void affine_ptx(const float* x, float* out, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(value) : "f"(x[i]), "f"(scale), "f"(-1.0f));
    out[i] = value;
}

__global__ void warp_sum(const float* x, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float value = i < n ? x[i] : 0.0f;
    for (int offset = logical_group / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset, logical_group);
    }
    if (i < n && threadIdx.x % logical_group == 0) out[i / logical_group] = value;
}

float* allocate(std::size_t elements) {
    float* pointer = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer), elements * sizeof(float)));
    return pointer;
}

int run(const std::string& mode, int n) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    char pci_bus[32] = {};
    CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), 0));
    std::printf("device=cuda:0 model=%s pci_bus=%s\n", prop.name, pci_bus);

    const int outputs = mode == "warp_sum" ? (n + logical_group - 1) / logical_group : n;
    std::vector<float> x(n), out(outputs, std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < n; ++i) x[i] = fixture(i);
    const float scale = 1.0f + 0x1p-23f;
    if (n && mode == "affine_ptx") x[0] = 1.0f - 0x1p-23f; // Exercises fused rounding.
    const int launches = n ? 1 : 0;
    if (launches) {
        float* dev_x = allocate(n);
        float* dev_out = allocate(outputs);
        CUDA_CHECK(cudaMemcpy(dev_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int grid = (n + threads - 1) / threads;
        if (mode == "bias_relu") bias_relu<<<grid, threads>>>(dev_x, dev_out, n);
        else if (mode == "affine_ptx") affine_ptx<<<grid, threads>>>(dev_x, dev_out, n, scale);
        else warp_sum<<<grid, threads>>>(dev_x, dev_out, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(out.data(), dev_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dev_out));
        CUDA_CHECK(cudaFree(dev_x));
    }

    Comparison comparison;
    for (int i = 0; i < outputs; ++i) {
        float expected = 0.0f;
        if (mode == "bias_relu") expected = std::max(x[i] - 0.125f, 0.0f);
        else if (mode == "affine_ptx") expected = std::fma(x[i], scale, -1.0f);
        else {
            const int begin = i * logical_group;
            for (int j = begin; j < std::min(begin + logical_group, n); ++j) expected += x[j];
        }
        comparison.add(out[i], expected);
    }
    const bool pass = comparison.passes();
    std::printf("{\"mode\":\"%s\",\"device\":\"cuda:0\",\"pci_bus\":\"%s\","
                "\"n\":%d,\"checked\":%d,\"launches\":%d,\"first\":",
                mode.c_str(), pci_bus, n, outputs, launches);
    if (!outputs || !std::isfinite(out[0])) std::printf("null");
    else std::printf("%.9g", out[0]);
    std::printf(",\"max_abs_diff\":%.9g,\"nonfinite\":%d,\"parity\":%s}\n",
                comparison.max_abs_diff, comparison.nonfinite, pass ? "true" : "false");
    return pass ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: migration {bias_relu|affine_ptx|warp_sum} n");
        const std::string mode = argv[1];
        if (mode != "bias_relu" && mode != "affine_ptx" && mode != "warp_sum") {
            throw std::invalid_argument("unknown workload");
        }
        return run(mode, integer_arg(argv[2], 0, 1 << 24));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
