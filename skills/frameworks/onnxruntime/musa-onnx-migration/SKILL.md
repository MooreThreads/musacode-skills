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

1. 确认用户接受 ONNX Runtime 入口，原权重、预处理、输出字段与动态维度契约一致。用探测出的包和 provider 能力选 opset；锁定外部数据文件、目标输入形状和命名。真实模型先验一个合法形状，再验证已约定的动态点。
2. 从同一个物化输入喂原框架、ORT CPU 和 ORT MUSA。先过原框架 vs ORT CPU 的导出门，再过 ORT CPU vs MUSA EP 的设备门。已有 ONNX 时明确原框架对照是否可取得。
3. 记录已加载 wheel / Plugin 身份和可用 provider，MUSA EP 优先。目标发行件支持时在创建 session 前配置 `session.disable_cpu_ep_fallback=1`，并关闭 Python session 的 fallback。用 profiling 或分区日志核对关键计算节点在 MUSA 上。用户认可的 shape/metadata CPU 边界逐项记录，与无回退模式分别报结论。仅有 provider 列表无法证明节点执行位置。
4. 遇 unsupported op 记录 `domain/op/since_version/dtype/layout`。环境、注册与捕获证据参考 [运行链路检查](references/runtime-boundaries.md)。仅在约定使用固定 workload 时考虑自由维度覆盖，保留动态输入约束与原有捕获安全门。把 capture 和 replay 分别作为证据。
