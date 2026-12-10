#include <torch/extension.h>

bool is_current_device(int index);

at::Tensor affine(const at::Tensor& input, double scale, double bias) {
    TORCH_CHECK(input.is_cuda(), "expected a CUDA tensor");
    TORCH_CHECK(is_current_device(input.get_device()), "unexpected current device");
    return input.mul(scale).add(bias);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("affine", &affine);
}
