from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="affine-sample",
    packages=["pipeline"],
    ext_modules=[
        CUDAExtension(
            "pipeline._affine",
            ["csrc/binding.cpp", "csrc/device.cu"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
