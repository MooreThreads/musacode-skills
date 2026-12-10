#include <musa_runtime.h>

#include <chrono>
#include <cstring>
#include <limits>
#include <string>

#include "fixture.hpp"

namespace {

constexpr int threads = 256;
constexpr int batches = 7;

void check(musaError_t status, const char* expr) {
    if (status != musaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expr, musaGetErrorString(status));
        std::exit(2);
    }
}
#define MUSA_CHECK(expr) check((expr), #expr)

__global__ void probe_empty() {}

__global__ void probe_copy(const float* x, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}

__global__ void probe_axpy(const float* x, const float* y, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaf(0.5f, x[i], y[i]);
}

__global__ void probe_fma(const float* x, float* out, int n, int steps, float a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float initial = x[i];
    float r0 = initial;
    float r1 = initial + 0.125f;
    float r2 = initial + 0.25f;
    float r3 = initial + 0.5f;
    for (int k = 0; k < steps; ++k) {
        r0 = fmaf(r0, a, 0.03125f);
        r1 = fmaf(r1, a, 0.0625f);
        r2 = fmaf(r2, a, -0.03125f);
        r3 = fmaf(r3, a, -0.0625f);
    }
    out[i] = (r0 + r1) + (r2 + r3);
}

__global__ void probe_transpose(const float* x, float* out, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        const int row = i / cols;
        const int col = i % cols;
        out[col * rows + row] = x[i];
    }
}

__global__ void probe_row_sum(const float* x, float* out, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0;
    for (int col = 0; col < cols; ++col) sum += x[row * cols + col];
    out[row] = sum;
}

__global__ void probe_scale(const float* x, float* temp, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) temp[i] = 0.5f * x[i];
}

__global__ void probe_add_bias(const float* temp, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = temp[i] + 0.25f;
}

float fma_reference(float initial, int steps, float a) {
    float state[] = {initial, initial + 0.125f, initial + 0.25f, initial + 0.5f};
    const float bias[] = {0.03125f, 0.0625f, -0.03125f, -0.0625f};
    for (int step = 0; step < steps; ++step) {
        for (int i = 0; i < 4; ++i) state[i] = std::fma(state[i], a, bias[i]);
    }
    return (state[0] + state[1]) + (state[2] + state[3]);
}

struct Workload {
    std::string mode;
    int rows;
    int cols;
    int repeats;

    int input_count() const {
        if (mode == "empty") return 0;
        if (mode == "fma") return rows;
        return rows * cols;
    }

    int output_count() const {
        return mode == "row_sum" ? rows : input_count();
    }

    void launch(const float* x, const float* y, float* out, float* temp, float a) const {
        const int n = input_count();
        const int grid = (n + threads - 1) / threads;
        if (mode == "empty") probe_empty<<<1, 1>>>();
        else if (mode == "copy") probe_copy<<<grid, threads>>>(x, out, n);
        else if (mode == "axpy") probe_axpy<<<grid, threads>>>(x, y, out, n);
        else if (mode == "fma") probe_fma<<<grid, threads>>>(x, out, n, cols, a);
        else if (mode == "transpose") probe_transpose<<<grid, threads>>>(x, out, rows, cols);
        else if (mode == "row_sum") {
            probe_row_sum<<<(rows + threads - 1) / threads, threads>>>(x, out, rows, cols);
        } else {
            probe_scale<<<grid, threads>>>(x, temp, n);
            probe_add_bias<<<grid, threads>>>(temp, out, n);
        }
    }

    float reference(const std::vector<float>& x, const std::vector<float>& y,
                    const std::vector<float>& fma_table, int i) const {
        if (mode == "copy") return x[i];
        if (mode == "axpy") return std::fma(0.5f, x[i], y[i]);
        if (mode == "fma") return fma_table[i % 257];
        if (mode == "transpose") return x[(i % rows) * cols + i / rows];
        if (mode == "row_sum") {
            double sum = 0;
            for (int col = 0; col < cols; ++col) sum += x[i * cols + col];
            return static_cast<float>(sum);
        }
        return 0.5f * x[i] + 0.25f;
    }
};

float* allocate(std::size_t elements) {
    float* pointer = nullptr;
    if (elements) MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&pointer), elements * sizeof(float)));
    return pointer;
}

void emit_times(const std::vector<double>& values) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::printf("%s%.9g", i ? "," : "", values[i]);
    }
}

int run(const Workload& load) {
    int device_count = 0;
    MUSA_CHECK(musaGetDeviceCount(&device_count));
    if (device_count != 1) throw std::runtime_error("expose exactly one authorized MUSA device");
    MUSA_CHECK(musaSetDevice(0));
    musaDeviceProp prop{};
    MUSA_CHECK(musaGetDeviceProperties(&prop, 0));
    char pci_bus[32] = {};
    MUSA_CHECK(musaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), 0));
    std::printf("device=musa:0 model=%s pci_bus=%s visible=%d\n", prop.name, pci_bus, device_count);

    const int n = load.input_count();
    const int out_count = load.output_count();
    std::vector<float> x(n), out(out_count, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> y(load.mode == "axpy" ? n : 0);
    for (int i = 0; i < n; ++i) x[i] = fixture(i);
    for (int i = 0; i < static_cast<int>(y.size()); ++i) y[i] = fixture(i + 17);
    const float a = 0.9990234375f;

    float* dev_x = allocate(n);
    float* dev_y = allocate(y.size());
    float* dev_out = allocate(out_count);
    float* temp = allocate(load.mode == "blend" ? n : 0);
    if (n) MUSA_CHECK(musaMemcpy(dev_x, x.data(), x.size() * sizeof(float), musaMemcpyHostToDevice));
    if (!y.empty()) {
        MUSA_CHECK(musaMemcpy(dev_y, y.data(), y.size() * sizeof(float), musaMemcpyHostToDevice));
    }
    if (out_count) {
        MUSA_CHECK(musaMemcpy(dev_out, out.data(), out.size() * sizeof(float), musaMemcpyHostToDevice));
    }

    const int warmup = std::min(load.repeats, 5);
    for (int i = 0; i < warmup; ++i) load.launch(dev_x, dev_y, dev_out, temp, a);
    MUSA_CHECK(musaGetLastError());
    MUSA_CHECK(musaDeviceSynchronize());

    musaEvent_t start{}, stop{};
    MUSA_CHECK(musaEventCreate(&start));
    MUSA_CHECK(musaEventCreate(&stop));
    std::vector<double> event_us, wall_us;
    for (int batch = 0; batch < batches; ++batch) {
        const auto begin = std::chrono::steady_clock::now();
        MUSA_CHECK(musaEventRecord(start, 0));
        for (int i = 0; i < load.repeats; ++i) load.launch(dev_x, dev_y, dev_out, temp, a);
        MUSA_CHECK(musaGetLastError());
        MUSA_CHECK(musaEventRecord(stop, 0));
        MUSA_CHECK(musaEventSynchronize(stop));
        const auto end = std::chrono::steady_clock::now();
        float milliseconds = 0.0f;
        MUSA_CHECK(musaEventElapsedTime(&milliseconds, start, stop));
        event_us.push_back(1000.0 * milliseconds / load.repeats);
        wall_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count() / load.repeats);
    }
    if (out_count) {
        MUSA_CHECK(musaMemcpy(out.data(), dev_out, out.size() * sizeof(float), musaMemcpyDeviceToHost));
    }
    std::vector<float> fma_table;
    if (load.mode == "fma") {
        for (int i = 0; i < 257; ++i) fma_table.push_back(fma_reference(fixture(i), load.cols, a));
    }
    Comparison comparison;
    for (int i = 0; i < out_count; ++i) comparison.add(out[i], load.reference(x, y, fma_table, i));

    MUSA_CHECK(musaEventDestroy(start));
    MUSA_CHECK(musaEventDestroy(stop));
    for (float* pointer : {temp, dev_out, dev_y, dev_x}) {
        if (pointer) MUSA_CHECK(musaFree(pointer));
    }
    const bool pass = comparison.passes();
    std::printf("{\"mode\":\"%s\",\"device\":\"musa:0\",\"pci_bus\":\"%s\","
                "\"rows\":%d,\"cols\":%d,\"repeats\":%d,\"warmup\":%d,\"checked\":%d,"
                "\"max_abs_diff\":%.9g,\"nonfinite\":%d,\"parity\":%s,"
                "\"event_us_p50\":%.9g,\"wall_us_p50\":%.9g,\"event_us\":[",
                load.mode.c_str(), pci_bus, load.rows, load.cols, load.repeats, warmup,
                out_count, comparison.max_abs_diff, comparison.nonfinite,
                out_count ? (pass ? "true" : "false") : "null",
                median(event_us), median(wall_us));
    emit_times(event_us);
    std::printf("],\"wall_us\":[");
    emit_times(wall_us);
    std::puts("]}");
    return pass ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) {
            throw std::invalid_argument(
                "usage: op-probe {empty|copy|axpy|fma|transpose|row_sum|blend} rows cols repeats");
        }
        const Workload load{argv[1], integer_arg(argv[2], 1, 1 << 26),
                            integer_arg(argv[3], 1, 1 << 16), integer_arg(argv[4], 1, 5000)};
        const std::string& mode = load.mode;
        if (mode != "empty" && mode != "copy" && mode != "axpy" && mode != "fma"
            && mode != "transpose" && mode != "row_sum" && mode != "blend") {
            throw std::invalid_argument("unknown workload");
        }
        if (mode == "fma") {
            if (load.rows > (1 << 22) || load.cols > 4096) {
                throw std::invalid_argument("FMA probe exceeds bounded work size");
            }
        } else if (static_cast<long long>(load.rows) * load.cols > (1 << 26)) {
            throw std::invalid_argument("workload exceeds 2^26 elements");
        }
        return run(load);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
