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

1. 冻结已有 ONNX 原图、opset、外部权重、输入文件、目标 MUSA EP wheel 和库。对照同精度的 ORT CPU 独立 session，再对比两臂 MUSA 输出；使用静态图或允许的业务尺寸覆盖。记录最终 EP 列表和真实节点分派，尽可能以 `session.disable_cpu_ep_fallback=1` 验证。
2. 在同一引擎与 provider 上一次只改 `graph_optimization_level` 或一个受支持的融合配置，分臂导出优化图。比对 domain/op_type、Transpose 布局走廊、分区及命中数。检查并列的内建与自定义融合模式是否匹配实际输入，核 EP 注册、dtype/layout、动态形状和多消费者边界。只有实际执行次数和干净整图变化吻合，才归因给该融合。图另存重载时先核发射与墙钟同构。
3. 有拷贝先区分整图跨 EP 边界、图输入/输出拷贝与 op 内 small H2D。用全局 provider-aware 节点记录和 GPU 时间线交叉定位方向、次数、字节与空闲区间。优先排查重复 layout 转换、多余 Host 往返与常量形状链。动态控制输入必须保留语义。
4. 测 IOBinding 时输入和输出都绑定到已验证设备；分列 Host-Feed（每次都入拷、回读）与真实设备驻留（上下游同在设备）。两个口径分别做 pair。测 Graph 保持 IOBinding 全部不变、仅切 graph 配置；确认 wheel 支持固定地址 device OrtValue、实际全图分派与 capture/replay。先跑 A→B→A 输入刷新检查，回读同一批输出用于比对。
5. 以非 profile 会话测前后耗时和边界。诊断使用独立进程，按 [ORT 判据](references/ort-runtime-evidence.md)。保留未融合、未启用、精度变化或布局抵消的对照。若应用侧无法满足 capture 条件，保留 eager；图安全限制保留原值。
