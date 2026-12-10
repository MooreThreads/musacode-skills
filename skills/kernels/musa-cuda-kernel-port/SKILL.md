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

1. 用户给出 CUDA Kernel 文件或扩展绝对路径时，先在本次会话目标 MUSA 主机 上按原字面路径执行 `test -e` 并用 `sed` 完整读取源码，见`musa-environment-check`（源码核验流程）。本地缺失或仅搜 目标 MUSA 主机 的 `$HOME` 无结果时仍须核验原路径。锁上游修订、精确符号、数据布局、dtype、累加、math flags、对齐、索引、流、空输入和尾块。保留可核验参考。可用 CUDA 时复用原版同输入输出。本场景单卡题给出 CPU 独立 oracle，范围写为算子契约的 MUSA 对拍。缺上游运行证据时，将跨平台逐位等价留作待证。
2. 用共享 [CUDA 到 MUSA 映射](references/cuda-to-musa.md) 查 API/库映射。先检查目标 SDK 的原生库、已可用 GPU 算子和简单等价组合。需保留定制实现时，迁移到能独立编译的最小 `.mu`；Triton 路径先查后端能否为目标生成代码。PTX 按操作语义映射到已确认的目标 intrinsic 或可移植表达式，支持性不明确时先做[最小编译对照](#内联-ptx-最小编译对照)。
3. 用运行时卡型和编译器能力选择架构，核 SDK 头文件、累加类型和编译/链接参数。检查 warp 宽度、活跃掩码、partial subgroup、原子可见性、线程屏障及 stream 生命周期。半精度以本 SDK 头文件的类型与内建为准。隔离框架头、模板实例化和最小设备编译单元。构建扩展前过一遍 FP16/BF16 迁移与构建清单，核对 OpMath 头、FP32 中间运算、SDK 内建、源文件主名和架构参数。
4. 测正值、负值、零、尾部、极值和空/非法输入；对索引输出测同值规则。固定种子、预先设定逐元素误差与有限值门，小例可要求全量逐位一致。FP16/BF16 输出和参考先按低精度对拍与形状汇总显式升精度，检查指标有限性和余弦定义域，再按典型对齐与非对齐尾块分别报误差，汇总取覆盖形状的最大误差。不同输入需能触发不同输出；执行路径以设备符号、路由计数或禁回退加现场确认。
   - **禁止缩小输入幅值域凑误差达标**：精度验收必须覆盖目标性能形状与常规分布（如标准正态）输入，并在任一目标形状或所需 dtype 超出阈值时返回非零退出码；不得只对缩小后的小区间断言而把目标形状超差仅作打印却以 `rc=0` 宣告 `PASS`。
   - **多阶段融合低精度中间舍入对齐**：融合多步算子与框架分步 eager 参考对拍若出现超差 ULP 偏差，先核对参考在阶段边界是否做低精度回写舍入，优先对齐中间舍入语义并复测闭环，勿仅以量化步长豁免超差。
5. 给出源码、最小构建与运行脚本、设备证明、误差及退出状态，并从最终交付包根目录实跑复现脚本以核对源码与产物的相对路径完全一致。框架扩展另外验证 provider、注册、动态库 ABI 和实际 stream。独立样例与框架路径各自记录通过范围。只有具备明确约束时才比较跨设备的性能。

## 内联 PTX 最小编译对照

遇到 TMA、WGMMA、mbarrier 等专有内联 PTX，或怀疑目标 SDK 支持性时，在 1–2 次短命令内用相同目标架构、编译器和 flags 编译正常最小 `.mu` 与只引入该 PTX 或 SDK wrapper 的探针。分开记录两臂退出码和首条诊断。对照失败时先排查工具链。对照成功而探针失败时，将结论限定到该写法与当前工具链。两臂都成功时再查目标产物和语义。

远端默认 `/bin/sh`（`dash`）。各臂单独重定向到日志并在命令后立即取 `rc=$?`。启用了 `set -e` 时在 `if command …; then rc=0; else rc=$?; fi` 中捕获，避免 Bash 专有的 `${PIPESTATUS[0]}`、`pipefail` 和裸反引号。需要 Bash 特性时显式用 `bash script.sh`。

## 出处与验证

- [已实测] Wave 1 提交 `11d02661eac3080aeed72674eebed0ab7eed65de` 的 MTT S5000 编译对照（`mcc` 5.3.0、`mp_31`）。`fmaf` 对照编译通过，CUDA inline PTX 的 `f` 输出约束报错且退出码为 1。见 [PTX 与语义边界](references/portability-boundaries.md#出处与验证)。
- [未验证] Wave 2 算子优化任务约定给出目标 MUSA 主机 源码核验、半精度迁移构建、数值对拍、专有指令探针和远端 Shell 的要求。TMA、WGMMA、mbarrier 及 SDK wrapper 各自的支持性仍需在目标工具链上查证。

精度基础方法见共享 `musa-cpu-parity`。MUSA 侧汇编及同步细节见 架构与编译证据。
