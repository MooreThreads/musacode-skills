---
name: musa-cuda-kernel-port
description: |
  Port a custom CUDA C++, inline PTX, or Triton kernel to MUSA (.mu / mcc / Triton-MUSA), preserving boundary semantics, device execution, and numerical parity.
  将单个自定义 CUDA C++、内联 PTX 或 Triton Kernel 移植到 MUSA，对齐设备执行、边界语义与数值精度。
  Triggers: "CUDA kernel to MUSA", "port .cu to .mu", "PTX to MUSA", "Triton MUSA port", "CUDA 算子迁移", "Kernel 移植"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# CUDA Kernel 迁到 MUSA

- 从用户给定的源码、符号与输入契约迁移。若输入是目标 MUSA 主机上的路径，见[源码核验](references/preflight-probe.md#在目标-musa-主机核验源码)。API/库映射见共享 `references/cuda-to-musa.md`，可复用目标 SDK 原语或已有 GPU 算子。Triton 需要目标后端支持。PTX 迁移依赖指令语义与目标 intrinsic，见 [PTX 与语义边界](references/portability-boundaries.md)。
- 算子移植交付能独立用 mcc 构建的 MUSA 源码，在 MUSA 单卡实跑，按用户请求的 FP32 规模、空输入及尾块对参考结果报告误差和清理记录。CPU 独立 oracle 可作参考，CPU 回退测到的数不当 MUSA 的数上报。可选用 CUDA 原版同输入补做跨平台对拍。缺上游运行证据时，将跨平台逐位等价留作待证。
- 迁移需符合原算子的 dtype、累加、布局、对齐、索引、warp/mask、同步和 stream 语义。[FP16/BF16 构建笔记](references/s5000-memory-codegen.md#fp16bf16-迁移与构建)给出 OpMath 头、SDK 内建、源文件主名和架构参数，[测量口径](references/measurement.md#低精度对拍与形状汇总)给出低精度对拍方法。
- **禁止缩小输入幅值域凑误差达标**。目标形状或所需 dtype 超差时如实报告，不能把只覆盖缩窄区间的成功当作整个目标域通过。多步低精度融合超差时，可核对分步 eager 参考的阶段回写舍入。
- 可选做法：用户要求更广覆盖或独立复现时，可补极值、非有限值、索引同值规则与非对齐形状，或从交付目录验证构建命令和相对路径。框架接入可查 provider、注册、动态库 ABI、实际 stream 和路由计数。

## 内联 PTX 最小编译对照

可选做法：TMA、WGMMA、mbarrier 或目标 SDK 支持性不明时，可用相同架构和 flags 编译正常最小 `.mu` 与只引入该 PTX 或 SDK wrapper 的探针，保留各自退出码和首条诊断。对照通过、探针失败时，结论限于所试写法和工具链。编译通过仅说明该写法可编译。

远端默认 `/bin/sh`（`dash`）。各臂可单独重定向到日志并在命令后取 `rc=$?`。启用 `set -e` 时可用 `if command …; then rc=0; else rc=$?; fi`。Bash 特性如 `${PIPESTATUS[0]}`、`pipefail` 可显式用 `bash script.sh`。

## 出处与验证

- S5000 编译对照（`mcc` 5.3.0、`mp_31`）。`fmaf` 对照编译通过，CUDA inline PTX 的 `f` 输出约束报错且退出码为 1。见 [PTX 与语义边界](references/portability-boundaries.md#出处与验证)。
- 收录了目标 MUSA 主机源码核验、半精度迁移构建、数值对拍、专有指令探针和远端 Shell 用法。TMA、WGMMA、mbarrier 及 SDK wrapper 的支持性取决于目标工具链。

精度方法见共享 `musa-cpu-parity`。
