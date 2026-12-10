---
name: musa-kernel-opt
description: |
  End-to-end MUSA kernel engineering guide for SOL/mcu/Roofline performance analysis, custom CUDA/PTX/Triton kernel porting, and MUSA kernel micro-optimization.
  MUSA 单算子与自定义 Kernel 工程总控：统筹 SOL/mcu/Roofline 分析、CUDA/PTX/Triton 算子迁移与 MUSA Kernel 调优验收。
  Triggers: "MUSA kernel optimization", "MUSA operator tuning", "SOL mcu Roofline", "MUSA 算子优化", "自定义 Kernel 优化"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# MUSA 算子优化总控指南

在 MUSA 单卡上分析、迁移或优化单个算子与自定义 Kernel，交付可复跑的正确性、性能与诊断证据。整模型、整服务和图级融合请使用 `musa-perf-tuning`；整仓或通用脚本的 CUDA 迁移请使用 `musa-cuda-migration`。

## 输入与验收契约

- **算子 (`kernel`)**：源码或最小复现优先；仓库输入需定位到 commit、文件、入口符号和实际执行分支。
- **负载 (`workload`)**：固定 shape、dtype、累加类型、stride、对齐、布局、边界 case、调用次数及流/Graph 模式。
- **目标 (`goal`)**：明确做 SOL 上限计算、mcu 计数器/IR 分析、Roofline 判定、CUDA Kernel 迁移还是已有 MUSA 算子提速。
- **证据门禁**：设备与真实执行路径、输入契约、同步计时窗口、数值对照与显存清零全部通过才判定 PASS；不得通过缩小输入幅值域凑误差达标。

## 环境探测与执行约束

1. 先执行 [算子环境预检](references/workflows/preflight-probe.md)（并可配合 `musa-environment-check` / `musa-gpu-inspect`），核对物理卡型、可见设备映射、驱动、当前占用、`mcc` 编译链、MUSA Runtime 与 Profiler 可用性。
2. 所有编译产物、临时脚本与日志放入独立工作目录，保护基础环境中的 `torch`、`torch_musa`、`numpy`、SDK 与驱动。
3. 跑前在独占卡记录空载 `0 MiB`，退出进程后复核显存归零；共享环境记录前后基线并证明自身进程完全退出。

## 场景路由

| 任务类型 | 推荐配合技能 | 核心参考资料 |
|---|---|---|
| SOL / mcu / Roofline 瓶颈分析 | `musa-kernel-analysis` | [测量与判定](references/measurement.md)、[架构与编译证据](references/architecture.md) |
| CUDA C++ / PTX / Triton Kernel 迁到 MUSA | `musa-cuda-kernel-port` | [PTX 与语义边界](references/portability-boundaries.md)、[CUDA 到 MUSA 映射](references/cuda-to-musa.md) |
| 已有 MUSA 算子继续调优 | `musa-kernel-tuning` | [S5000 访存与编译](references/s5000-memory-codegen.md) |
| 最小 Native (`.mu`) / Triton 微基准 | `musa-kernel-microbench` | [测量与判定](references/measurement.md) |
| S5000 整模型推理 `msys` / `torch.profiler` 剖析 | `musa-profile-s5000` | [故障分流](references/pitfalls.md) |

## 交付与复现

- **限时交付原则**：有时间限制时先尽早交付可用版本与结论，测出更好结果再覆盖；临近时限停止新尝试，优先收尾与清场。

使用 [验收报告模板](templates/report-template.md) 与 [三段式复现模板](templates/user-repro-3steps.md)，写明目标、硬件与真实路径、测量条件、误差与净设备事件窗口、产物路径和复现命令。
