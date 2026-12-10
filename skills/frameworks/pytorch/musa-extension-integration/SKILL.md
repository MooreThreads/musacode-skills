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

## 审计源和工具链

从真实导入名回溯 `setup.py`、`pyproject.toml` 或 CMake，区分宿主绑定、已有 MUSA 实现与需要移交算子优化的 CUDA Kernel/PTX。优先接入与目标栈匹配的上游实现。先按`musa-environment-check`（迁移前预检）在目标 MUSA 主机 对用户给出的绝对扩展路径执行原字面 `test -e "$abs_path"`。禁止拼接 `$HOME`，完成路径核查前禁止按缺件从零重写。

迁移前完整读原构建入口（包括 `setup.py`）、binding 的全部导出、相关头文件和 dtype 分派列表。逐导出记录布局、设备、流以及支持的 dtype。检查 `AT_DISPATCH_FLOATING_TYPES_AND_HALF`、`at::kHalf` 和 BF16 相关分支，保留原有 CPU/CUDA 路径及 MUSA 侧的等价 dtype 分派。原实现支持 FP16 或 BF16 时，把对应实参逐一传入真实扩展，在真卡核对设备、dtype 和参考结果。构建成功只覆盖编译层，对照按原有 dtype 逐项收证。

下面的命令在目标解释器和隔离构建目录内运行。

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

- 在有 `musify-text` 的 SDK 中，可先执行 `musify-text --help`，再用 `musify-text --terminal source.cu > source.mu` 生成候选并审 diff。若匹配的 torch_musa 提供 `SimplePorting` CLI，先读 `python -m torch_musa.utils.simple_porting --help`。已有的同级 `<源目录>_musa` 可能被工具重建，只在专用副本转换。
- 转换后扫宿主与设备源：`rg -ni 'kCUDA|CUDAExtension|nvcc|TensorOptions|cuda[A-Z_]|get(Current|Default).*Stream|__global__|asm\s*\(' path/to/src`。按调用方传入的张量派生分配 options，核对现有 dtype、layout、device guard 与当前流。检查遗留 CUDA 库和注册条件。仅支持连续输入的代码在绑定层显式校验布局。

## 目标 MUSA 主机 工具与构建配置

- 远端非交互命令按 `/bin/sh` 编写，`dash` 下用普通命令捕获退出码，避免 `set -o pipefail` 和 `${PIPESTATUS[0]}`。脚本依赖 Bash 时显式执行 `bash script.sh`。
- `mthreads-gmi 2.3.3` 的 `--query-gpu` 会报错。用 `mthreads-gmi -q -i 0` 读 UUID、显存 `Used` 和 GPU 利用率，用 `mthreads-gmi` 查看进程表。`mthreads-gmi -L` 的 `(UUID : <uuid>)` 格式在冒号两侧有空格，该版本的 UUID 无 `GPU-` 前缀。框架逻辑卡与清单的对应关系可用原生 PCI Bus ID 核对，比较各十六进制字段时忽略前导零。
- `TORCH_MUSA_ARCH_LIST` 接受纯数字架构号，如 S5000 用 `TORCH_MUSA_ARCH_LIST=31`。传 `mp_31` 会报 `ValueError: Unknown MUSA arch (mp_31)`。`mp_` 前缀用于 `mcc --offload-arch=mp_31`。核对展开的实际编译行。
- 同目录的 `.cpp` 与 `.mu` 源文件使用不同主文件名，如 `ext_binding.cpp` 与 `ext_kernel.mu`。同名的 `ext.cpp` 与 `ext.mu` 会争用 `ext.o`。Ninja 报 `multiple rules generate ...o` 时检查 `build.ninja` 的输出目标并改用不同文件名。

## 编译与导入

下面是 setuptools 的 MUSA 分支骨架，接回项目现有 packager。保留项目的扩展模块名、Python 导入名及 CUDA 分支；用目标版本的源代码和实际构建命令确认编译选项。

```python
from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

extension = MUSAExtension(
    name="package._ops",
    sources=["csrc/ext_binding.cpp", "csrc/ext_kernel.mu"],
    extra_compile_args={"cxx": ["-O2"], "mcc": ["-O2"]},
)
# setup(..., ext_modules=[extension], cmdclass={"build_ext": BuildExtension})
```

1. 在干净候选目录用同一解释器构建，例如 `MAX_JOBS=2 python setup.py build_ext --inplace`。使用 pip 构建的项目，在确认依赖已就绪后用隔离解释器执行 `python -m pip install --no-build-isolation --no-deps .`。记录展开的 `mcc`、`--offload-arch`、include 和链接配置。架构由目标版 `MUSAExtension` 推导或通过它支持的 `TORCH_MUSA_ARCH_LIST` 显式指定。
2. 在新进程导入实际模块，打印 `__file__`，对目标文件执行 `sha256sum`。需要排错时用 `file`、`readelf -h`、`readelf -d` 检查 ELF 与依赖；对可信的目标工件可用 `ldd` 核查动态库实际解析路径。
3. 调用扩展，再从原用户入口跑同源对照。记录回传前设备与 dtype、原生调用位点、结果与清理证据。用至少两种输入，涉及 side stream 时按[流与布局检查](references/async-layout-precision.md)加边界验证。错误分层见[运行链路检查](references/runtime-boundaries.md)。

[已实测] 2026-11-29 MTT S5000 的 `verify-on-card.log` 记录了数值架构号与 `mp_31` 反例、不同主文件名的混合构建、扩展导入和逐 dtype 设备对拍。日志中 `.mu` 负责当前卡校验，张量计算调用 ATen。

[已实测] 2026-11-29 MTT S5000 的 `runner-gmi-probe.log`、`verify-on-card.log` 记录了 `--query-gpu` 失败、`-q -i 0` 回退、`-L` UUID 核对及非交互 Shell 调用 Bash。相同版本下原生 UUID 接口只返回了 UUID 的前 4 字节，设备绑定改用原生 PCI Bus ID 与 `-q` 对照，详见同轮 `runner-native-identity.log`。

[已实测] 2026-11-29 MTT S5000 的 `runner-ninja-collision.log` 在同名 `.cpp` / `.mu` 反例中复现了 `multiple rules generate ...o`，并确认远端 `/bin/sh` 为 `dash`。

[未验证] 完整源码审计流程出处为 2026-11-29 Wave 2 扩展交接约定。路径核验沿用 `musa-environment-check`（迁移前预检）。

[未验证] 工具链探针、转换和其他构建入口的出处为 [torch_musa v2.7.1 MUSAExtension 源码](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/utils/musa_extension.py)、[SimplePorting 源码](https://github.com/MooreThreads/torch_musa/blob/main/torch_musa/utils/simple_porting.py) 和 [MUSA SDK 5.2.0 musify 文档](https://docs.mthreads.com/musa-sdk/version-5.2.0/toolkits/musify/)。

[已实测] KB《torch 的 kCUDA 漏映射编译过、运行期才炸》记录过 S5000、torch_musa 2.7.1 上宿主分配仍用 `torch::kCUDA` 导致首次调用报 CUDA backend 错误，编译和导入均成功。
