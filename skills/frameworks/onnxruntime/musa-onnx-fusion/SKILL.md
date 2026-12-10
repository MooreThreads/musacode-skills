---
name: musa-onnx-fusion
description: |
  Audit and optimize ONNX Runtime MUSA graph optimization levels, operator fusion, boundary Memcpy overhead, IOBinding, and MUSA Graph replay.
  测量并调优 ONNX Runtime MUSA 的图优化级别、算子融合、跨 EP 边界拷贝、IOBinding 与 MUSA Graph 整模型收益。
  Triggers: "ORT MUSA fusion", "ONNX graph optimization MUSA", "IOBinding MUSA", "ONNX 算子融合", "ORT 图优化"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: onnxruntime
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# ONNX 优化与拷贝审计

## 版本与实际分派

若使用 `onnx 1.23+` 的 `helper.make_model(...)` 构造测试图，须显式传 `ir_version=10`（或沿用样例的 `ir_version=8`，ORT-MUSA `1.23` 最高支持 `ir_version=11`，而 `onnx 1.23` 默认生成 `14`）；PyTorch `2.9` 导出 ONNX 须传 `dynamo=False`。

`session.disable_cpu_ep_fallback=1` 可用于检查是否存在 CPU 落点。ONNX 融合调优关注两臂实际设备分派，见 [ORT 判据](references/ort-runtime-evidence.md)。独立 CPU session 可提供同精度数值参考。

| 对照项 | 判断依据 |
|---|---|
| `graph_optimization_level` 或融合开关 | 融合对照时对比同源 Conv 图关闭与全开两臂的 Conv+Relu 融合、分派、输出精度和延迟。模式匹配受 EP 注册、dtype/layout、动态 shape 和多消费者边界影响。诊断时可查优化图的 domain/op_type、命中数和 Transpose，或用实际执行和未插桩耗时核实归因 |
| Memcpy | provider-aware 节点记录与 GPU 时间线可区分跨 EP、图输入输出与 op 内 small H2D，并定位方向、次数、字节和空闲区间。重复 layout 转换、Host 往返、常量形状链是候选，动态控制输入保留其语义 |
| IOBinding | Host-Feed 包含每次入拷/回读，设备驻留路径的输入和输出均绑定到对应设备。用户要求拆解拷贝成本时可比较两种口径 |
| Graph | 依赖 wheel 支持、固定地址的 device OrtValue、实际图分派和 capture/replay。可用相同 IOBinding 的 eager 路径比延迟，用不同输入 A→B→A 排查陈旧输出。capture 条件不成立时可沿用 eager |
