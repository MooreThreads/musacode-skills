#include <cuda_runtime.h>

bool is_current_device(int index) {
    int current = -1;
    return cudaGetDevice(&current) == cudaSuccess && current == index;
}
