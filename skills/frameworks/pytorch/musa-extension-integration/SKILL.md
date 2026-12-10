---
name: musa-extension-integration
description: |
  Integrate custom C++/CUDA/MUSA PyTorch extensions into torch_musa builds (MUSAExtension), package loading, and device dispatch with real execution verification.
  将仓库内自定义 C++/CUDA/MUSA 扩展接入 torch_musa 构建、包加载与设备分派，并完成真实扩展调用与同卡数值验收。
  Triggers: "MUSAExtension", "torch_musa C++ extension", "CUDA extension to MUSA", "MUSA 扩展编译", "PyTorch 扩展接入"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# CUDA 扩展接入

## 源码和工具链

真实导入名对应 `setup.py`、`pyproject.toml` 或 CMake 中的源清单。项目级接入可复用与目标栈匹配的 MUSA 实现，CUDA Kernel/PTX 改写归算子优化。用户给的绝对路径存疑时，可用`目标 MUSA 主机路径探针`。

原 binding 的导出、头文件和接口约束决定 MUSA 分派。`AT_DISPATCH_FLOATING_TYPES_AND_HALF` 含 Half，BF16 看实际宏或分支。真实调用按任务约定覆盖 dtype。迁移接入沿用设备、布局和流语义以及用户需要兼容的 CPU/CUDA 路径。

工具链或 ABI 存疑时，可在目标解释器和隔离构建目录使用下面的探针。

```bash
uname -m
mcc --version
c++ --version
ninja --version
python - <<'PY'
import inspect
import sys
import sysconfig
import torch
import torch_musa
from torch_musa.utils import musa_extension as ext

print(sys.executable, sysconfig.get_config_var("SOABI"))
print(torch.__version__, torch.__file__, torch_musa.__file__)
print(ext.MUSA_HOME, ext.__file__, inspect.signature(ext.MUSAExtension))
PY
```

- SDK 的 `musify-text --help` 和 torch_musa 的 `python -m torch_musa.utils.simple_porting --help` 可查各版本选项。`musify-text --terminal source.cu > source.mu` 可生成候选，转换差异可用 diff 查看。已有的同级 `<源目录>_musa` 可能被工具重建，只在专用副本转换。
- 如需定位转换残留，可运行 `rg -ni 'kCUDA|CUDAExtension|nvcc|TensorOptions|cuda[A-Z_]|get(Current|Default).*Stream|__global__|asm\s*\(' path/to/src`。张量分配 options 可由调用方张量派生。dtype、layout、device guard、当前流、CUDA 库和注册条件都可能影响分派。仅支持连续输入时可在绑定层校验布局。

## 目标 MUSA 主机工具与构建配置

- 实测远端非交互 shell 为 `dash`，不支持 `set -o pipefail` 和 `${PIPESTATUS[0]}`。可用普通命令捕获退出码，Bash 脚本可显式执行 `bash script.sh`。
- `mthreads-gmi 2.3.3` 的 `--query-gpu` 会报错。用 `mthreads-gmi -q -i 0` 读 UUID、显存 `Used` 和 GPU 利用率，用 `mthreads-gmi` 查看进程表。`mthreads-gmi -L` 的 `(UUID : <uuid>)` 格式在冒号两侧有空格，该版本的 UUID 无 `GPU-` 前缀。框架逻辑卡与清单的对应关系可用原生 PCI Bus ID 核对，比较各十六进制字段时忽略前导零。
- `TORCH_MUSA_ARCH_LIST` 接受纯数字架构号，如 S5000 用 `TORCH_MUSA_ARCH_LIST=31`。传 `mp_31` 会报 `ValueError: Unknown MUSA arch (mp_31)`。`mp_` 前缀用于 `mcc --offload-arch=mp_31`。架构存疑时可查看展开的实际编译行。
- 同目录的 `.cpp` 与 `.mu` 源文件使用不同主文件名，如 `ext_binding.cpp` 与 `ext_kernel.mu`。同名的 `ext.cpp` 与 `ext.mu` 会争用 `ext.o`。Ninja 报 `multiple rules generate ...o` 时检查 `build.ninja` 的输出目标并改用不同文件名。
- `.mu` 中使用 `at::opmath_type` 时显式加 `#include <ATen/OpMathType.h>`。报 `no template named 'opmath_type' in namespace 'at'` 时检查该头文件。

`OpMathType.h` 提示沿用算子优化场景 2026-11-29 约定，本次任务未在 目标环境复跑。

## 编译与导入

下面是可接入现有 packager 的 setuptools MUSA 分支骨架。原扩展模块名与 Python 导入名关系到入口兼容，所需 CUDA 分支仍可沿用。编译选项可查目标版本的源代码与实际构建命令。

```python
from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

extension = MUSAExtension(
    name="package._ops",
    sources=["csrc/ext_binding.cpp", "csrc/ext_kernel.mu"],
    extra_compile_args={"cxx": ["-O2"], "mcc": ["-O2"]},
)
# setup(..., ext_modules=[extension], cmdclass={"build_ext": BuildExtension})
```

- 同一解释器在隔离候选目录可用 `MAX_JOBS=2 python setup.py build_ext --inplace`。依赖已齐的 pip 构建可用 `python -m pip install --no-build-isolation --no-deps .`。架构可由目标版 `MUSAExtension` 推导或用 `TORCH_MUSA_ARCH_LIST` 指定。展开的 `mcc`、`--offload-arch`、include 和链接参数体现实际配置。
- 工件身份可用新进程导入后的 `__file__` 和 `sha256sum` 核对。ELF 用 `file`、`readelf -h`、`readelf -d`，可信工件可用 `ldd` 查看依赖解析。编译、导入和实际设备调用的错误分层见 [运行链路](references/runtime-boundaries.md)。
- 首次调用报 CUDA backend 错误时，可检查宿主 binding 的 `torch::kCUDA` 分配及设备 guard。同卡原生参考见`证据口径`，side stream 见[流与布局](references/async-layout-precision.md)。

扩展迁移建议在独立副本编译并真实加载调用，用同卡原生实现及参考输出对拍，交付补丁与构建验证证据。

2026-11-29 MTT S5000 的 `verify-on-card.log` 记录了数值架构号与 `mp_31` 反例、不同主文件名的混合构建、扩展导入和逐 dtype 设备对拍。日志中 `.mu` 负责当前卡校验，张量计算调用 ATen。

2026-11-29 MTT S5000 的 `runner-gmi-probe.log`、`verify-on-card.log` 记录了 `--query-gpu` 失败、`-q -i 0` 回退、`-L` UUID 核对及非交互 Shell 调用 Bash。相同版本下原生 UUID 接口只返回了 UUID 的前 4 字节，设备绑定改用原生 PCI Bus ID 与 `-q` 对照，详见同轮 `runner-native-identity.log`。

2026-11-29 MTT S5000 的 `runner-ninja-collision.log` 在同名 `.cpp` / `.mu` 反例中复现了 `multiple rules generate ...o`，并确认远端 `/bin/sh` 为 `dash`。

完整源码审计流程出处为 2026-11-29 扩展交接约定。路径核验沿用 `迁移前预检`。

工具链探针、转换和其他构建入口的出处为 [torch_musa v2.7.1 MUSAExtension 源码](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/utils/musa_extension.py)、[SimplePorting 源码](https://github.com/MooreThreads/torch_musa/blob/main/torch_musa/utils/simple_porting.py) 和 [MUSA SDK 5.2.0 musify 文档](https://docs.mthreads.com/musa-sdk/version-5.2.0/toolkits/musify/)。

历史实测经验记录过 S5000、torch_musa 2.7.1 上宿主分配仍用 `torch::kCUDA` 导致首次调用报 CUDA backend 错误，编译和导入均成功。

## 最小可复现扩展样例

参见 [demo/affine-extension](demo/affine-extension/setup.py)（含 `setup.py`、`csrc/binding.cpp`、`csrc/device.cu` 与 `pipeline/workflow.py` 骨架）。
