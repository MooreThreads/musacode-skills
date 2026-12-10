---
name: musa-perf-tuning
description: |
  End-to-end MUSA inference performance tuning workflow: preflight, A/A noise floor and ABBA controlled benchmarking, E2E latency attribution, and framework-specific tuning with strict accuracy guardrails.
  为已能运行的 MUSA 推理模型或服务建立基线、执行同窗 A/A 与 ABBA 对照实验、拆解端到端瓶颈，并协调框架调优与带精度护栏的复现交付。
  Triggers: "MUSA performance tuning", "ABBA benchmark MUSA", "inference latency attribution", "MUSA 性能调优", "推理加速", "吞吐优化"
metadata:
  version: "1.0.0"
  category: workflows
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# MUSA 推理性能调优工作流

在已能产生有效输出的 MUSA 模型或推理服务上，通过同卡同窗对照实验定位瓶颈、验证候选优化，并交付带精度护栏的可复现结论。单算子底层重写请使用 `musa-kernel-opt`，模型无法启动请先用 `musa-model-bringup`，输出错误请先用 `musa-troubleshoot` / `musa-precision-bisect`。

## 调优起手式（冻结基线 + 科学对照）

1. 先按 [单卡性能预检](references/workflows/preflight-probe.md) 确认卡型、空闲状态、版本、缓存与依赖。
2. 冻结基线 A、精度参考与通过线（如连续输出 `cosine >= 0.999` 与最大绝对误差、离散输出在固定采样下逐项校验），每轮只改变一个变量得到候选 B。
3. 使用 [同窗 A/A 与 ABBA 基准方法](references/workflows/ab-benchmark.md) 建立噪声地板并做配对比较；收益未越过噪声线时如实判定证据不足，优化失败则保留基线。

## 调优路由

| 调优目标 | 入口 / 配合技能 | 核心参考 |
|---|---|---|
| PyTorch (`torch_musa`) 参数、编译与图调优 | `musa-torch-tuning` | `musa-inference-timing`、`musa-cpu-parity` |
| ONNX Runtime MUSA 图优化、融合与 IOBinding | `musa-onnx-fusion` | [ORT 运行时判据](references/knowledge/ort-runtime-evidence.md) |
| SGLang 服务吞吐、TTFT 与 TPOT 调优 | `musa-sglang-tuning` | [服务指标与容量](references/knowledge/service-metrics.md) |
| 端到端请求耗时与瓶颈拆解 | [端到端瓶颈归因](references/workflows/e2e-attribution.md) | [计时与边界契约](references/knowledge/measurement-contract.md) |
| 批大小、并发与显存工作点扫描 | `musa-batch-capacity` | [批处理扫描样例](demo/batch_sweep.py) |
| MTT S5000 `msys` / `torch.profiler` 与 MUSA Graph 剖析 | `musa-profile-s5000` | [Graph 捕获与回放证据](references/knowledge/musa-graph-replay.md) |
| 异常现象快速归因 | [性能故障速查矩阵](references/knowledge/failure-matrix.md) | [性能基线样例](demo/README.md) |

## 收口与交付

- 使用 [性能报告模板](templates/report-template.md) 与 [三段式复现模板](templates/user-repro-3steps.md) 交付完整命令、两臂指标、噪声线、精度护栏、显存与采纳/回滚结论。
- 基准测试在空闲卡运行，退出后确认目标卡显存归 `0 MiB` 且自身进程完全结束；不得为追求好看数字修改工作量、测量边界或精度门限。

- **限时交付原则**：有时间限制时先尽早交付可用版本与结论，测出更好结果再覆盖；临近时限停止新尝试，优先收尾与清场。
