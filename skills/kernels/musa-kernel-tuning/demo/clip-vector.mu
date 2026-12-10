#include <musa_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kThreads = 128;
constexpr int kPairs = 5;
constexpr int kWarmup = 10;
constexpr int kReplays = 50;
constexpr int kMaxSize = 1 << 24;
constexpr int kGuard = 4;
constexpr float kCanary = 1234.0f;

void check(musaError_t status, const char* operation) {
    if (status != musaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, musaGetErrorString(status));
        std::exit(2);
    }
}
#define MUSA_CHECK(operation) check((operation), #operation)

__device__ float clip(float x) {
    return fminf(fmaxf(x, -2.0f), 2.0f);
}

__global__ void clip_scalar(const float* input, float* output, int n, int* marker) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = clip(input[i]);
    if (i == 0) *marker = 1;
}

__global__ void clip_vector(const float* input, float* output, int n, int* marker) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    const int groups = n / 4;
    if (group < groups) {
        const float4 x = reinterpret_cast<const float4*>(input)[group];
        reinterpret_cast<float4*>(output)[group] =
            make_float4(clip(x.x), clip(x.y), clip(x.z), clip(x.w));
    } else if (group == groups) {
        for (int i = groups * 4; i < n; ++i) output[i] = clip(input[i]);
    }
    if (group == 0) *marker = 2;
}

int parse(const char* input, int max) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(input, &end, 10);
    if (errno || input == end || *end || value < 0 || value > max) {
        std::fprintf(stderr, "out of range [0,%d]: %s\n", max, input);
        std::exit(2);
    }
    return static_cast<int>(value);
}

struct Workload {
    int size;
    int input_offset;
    int output_offset;
};

struct DeviceBuffers {
    float* input;
    float* output;
    int* marker;
};

bool aligned(const void* pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % sizeof(float4) == 0;
}

void launch(bool vector, DeviceBuffers buffers, int size) {
    if (vector) {
        const int groups = (size + 3) / 4;
        clip_vector<<<(groups + kThreads - 1) / kThreads, kThreads>>>(
            buffers.input, buffers.output, size, buffers.marker);
    } else {
        clip_scalar<<<(size + kThreads - 1) / kThreads, kThreads>>>(
            buffers.input, buffers.output, size, buffers.marker);
    }
    MUSA_CHECK(musaGetLastError());
}

void validate(bool vector, DeviceBuffers buffers, Workload work,
              const std::vector<float>& input, float* raw_output, const char* label) {
    std::vector<float> output(work.output_offset + work.size + kGuard, kCanary);
    MUSA_CHECK(musaMemcpy(raw_output, output.data(), output.size() * sizeof(float),
                          musaMemcpyHostToDevice));
    MUSA_CHECK(musaMemset(buffers.marker, 0, sizeof(int)));
    launch(vector, buffers, work.size);
    MUSA_CHECK(musaDeviceSynchronize());
    int marker = 0;
    MUSA_CHECK(musaMemcpy(&marker, buffers.marker, sizeof(marker), musaMemcpyDeviceToHost));
    MUSA_CHECK(musaMemcpy(output.data(), raw_output, output.size() * sizeof(float),
                          musaMemcpyDeviceToHost));
    if (marker != (vector ? 2 : 1)) {
        std::fprintf(stderr, "%s: unexpected device path %d\n", label, marker);
        std::exit(3);
    }
    for (int i = 0; i < static_cast<int>(output.size()); ++i) {
        const int index = i - work.output_offset;
        float expected = kCanary;
        if (index >= 0 && index < work.size) {
            const float x = input[work.input_offset + index];
            expected = x < -2.0f ? -2.0f : (x > 2.0f ? 2.0f : x);
        }
        if (!std::isfinite(output[i]) || output[i] != expected) {
            std::fprintf(stderr, "%s: index %d got %g expected %g\n",
                         label, index, output[i], expected);
            std::exit(3);
        }
    }
}

struct Events {
    musaEvent_t start;
    musaEvent_t stop;
};

double time_us(bool vector, DeviceBuffers buffers, int n, Events events) {
    MUSA_CHECK(musaEventRecord(events.start, 0));
    for (int i = 0; i < kReplays; ++i) launch(vector, buffers, n);
    MUSA_CHECK(musaEventRecord(events.stop, 0));
    MUSA_CHECK(musaEventSynchronize(events.stop));
    float elapsed_ms = 0.0f;
    MUSA_CHECK(musaEventElapsedTime(&elapsed_ms, events.start, events.stop));
    if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0) {
        std::fprintf(stderr, "invalid event duration: %g ms\n", elapsed_ms);
        std::exit(4);
    }
    return elapsed_ms * 1000.0 / kReplays;
}

void print_device() {
    int count = 0;
    MUSA_CHECK(musaGetDeviceCount(&count));
    if (count != 1) {
        std::fprintf(stderr, "expose exactly one MUSA device, got %d\n", count);
        std::exit(2);
    }
    MUSA_CHECK(musaSetDevice(0));
    musaDeviceProp properties{};
    MUSA_CHECK(musaGetDeviceProperties(&properties, 0));
    char bus[32]{};
    MUSA_CHECK(musaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    std::printf("device=musa:0 name=%s pci=%s\n", properties.name, bus);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s N INPUT_OFFSET OUTPUT_OFFSET (FP32 elements)\n", argv[0]);
        return 2;
    }
    const Workload work{parse(argv[1], kMaxSize), parse(argv[2], 3), parse(argv[3], 3)};
    print_device();
    if (work.size == 0) {
        std::puts("{\"checked\":0,\"route\":\"empty\",\"vector_elements\":0,"
                  "\"scalar_elements\":0,\"launches\":0,\"pairs\":[]}");
        return 0;
    }

    std::vector<float> input(work.input_offset + work.size + kGuard);
    for (int i = 0; i < static_cast<int>(input.size()); ++i) {
        input[i] = static_cast<float>((i * 17) % 53 - 26) * 0.125f;
    }
    float* raw_input = nullptr;
    float* raw_output = nullptr;
    int* marker = nullptr;
    MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&raw_input), input.size() * sizeof(float)));
    MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&raw_output),
                          (work.output_offset + work.size + kGuard) * sizeof(float)));
    MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&marker), sizeof(int)));
    MUSA_CHECK(musaMemcpy(raw_input, input.data(), input.size() * sizeof(float),
                          musaMemcpyHostToDevice));

    const DeviceBuffers buffers{raw_input + work.input_offset, raw_output + work.output_offset,
                                marker};
    const bool vector = work.size >= 4 && aligned(buffers.input) && aligned(buffers.output);
    validate(false, buffers, work, input, raw_output, "baseline");
    validate(vector, buffers, work, input, raw_output, "candidate");

    for (int i = 0; i < kWarmup; ++i) {
        launch(false, buffers, work.size);
        launch(vector, buffers, work.size);
    }
    MUSA_CHECK(musaDeviceSynchronize());

    Events events{};
    MUSA_CHECK(musaEventCreate(&events.start));
    MUSA_CHECK(musaEventCreate(&events.stop));
    double baseline[kPairs];
    double candidate[kPairs];
    for (int i = 0; i < kPairs; ++i) {
        if (i % 2 == 0) {
            baseline[i] = time_us(false, buffers, work.size, events);
            candidate[i] = time_us(vector, buffers, work.size, events);
        } else {
            candidate[i] = time_us(vector, buffers, work.size, events);
            baseline[i] = time_us(false, buffers, work.size, events);
        }
    }
    MUSA_CHECK(musaEventDestroy(events.stop));
    MUSA_CHECK(musaEventDestroy(events.start));
    MUSA_CHECK(musaFree(marker));
    MUSA_CHECK(musaFree(raw_output));
    MUSA_CHECK(musaFree(raw_input));

    const int vector_elements = vector ? work.size - work.size % 4 : 0;
    const int launches = 2 * (1 + kWarmup + kPairs * kReplays);
    std::printf("{\"checked\":%d,\"guard_ok\":true,\"route\":\"%s\","
                "\"vector_elements\":%d,\"scalar_elements\":%d,\"launches\":%d,\"pairs\":[",
                work.size, vector ? "vector16" : "scalar", vector_elements,
                work.size - vector_elements, launches);
    for (int i = 0; i < kPairs; ++i) {
        std::printf("%s[%.9g,%.9g]", i == 0 ? "" : ",", baseline[i], candidate[i]);
    }
    std::puts("]}");
}
