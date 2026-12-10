---
name: musa-onnx-migration
description: |
  Migrate exportable CUDA inference entry points to ONNX Runtime MUSA while separating export error (PyTorch vs ORT-CPU) from backend error (ORT-CPU vs MUSA EP).
  将可导出的 CUDA 推理入口适配到 ONNX Runtime MUSA，拆分导出误差与后端执行误差并验证无静默 CPU 回退。
  Triggers: "CUDA to ONNX MUSA", "ONNX migration MUSA", "ORT MUSA migration", "CUDA 迁到 ONNX MUSA"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: onnxruntime
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# ONNX 兼容入口

适用于已有 ONNX 入口或用户接受切换到 ONNX Runtime 的迁移。

## 导出兼容

- 原权重、预处理、输出字段和动态维度沿用原契约。opset 由目标包与 provider 能力决定，外部数据文件、输入形状和输入名随模型一起核对。动态导出可用一个合法形状和约定的动态点检查。
- PyTorch `2.9` 导出须显式传 `dynamo=False`（默认 `dynamo=True` 依赖未预装的 `onnxscript`）；若用 `onnx 1.23+` 的 `helper.make_model(...)` 构图，须显式传 `ir_version=10`（或 `<=11`，避免默认 `ir_version=14` 超出 ORT-MUSA `1.23` 上限）。

## 导出与 EP 误差

- 同一份物化输入下，原框架 vs ORT CPU 定位导出偏差，ORT CPU vs MUSA EP 定位后端偏差。已有 ONNX 时，前一组对照取决于原框架是否可用。
- 记录已加载 wheel / Plugin 身份和可用 provider，MUSA EP 优先。用 profiling 或分区日志核对主要计算节点（MatMul、Gemm、Attention、Conv、LayerNorm 等）落在 MUSA 上即可；仅有 provider 列表无法证明节点执行位置。
- Shape、Gather、Mask、Cast 这类形状/元数据小节点留在 CPU 是 ORT 的正常分区，耗时通常在毫秒级：记一行（节点类型、个数、耗时占比）即可，**不要花时间去消除**。只有用户明确要求「零 CPU 节点」，或主要计算节点落到了 CPU 需要定位时，才在创建 session 前设 `session.disable_cpu_ep_fallback=1` 做诊断。
- 遇 unsupported op 记录 `domain/op/since_version/dtype/layout`。环境、注册与捕获证据参考 [运行链路检查](references/runtime-boundaries.md)。仅在约定使用固定 workload 时考虑自由维度覆盖，保留动态输入约束与原有捕获安全门。把 capture 和 replay 分别作为证据。
