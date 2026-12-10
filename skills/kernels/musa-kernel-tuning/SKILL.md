---
name: musa-kernel-tuning
description: |
  Build a same-source workbench for an existing MUSA operator to verify correctness, calibrate baselines, prove uninstrumented speedup, and validate real call paths.
  为已有 MUSA 算子搭建同源优化工作台，验证正确性、基线校准与无插桩净提速，再回到真实调用路径验收。
  Triggers: "MUSA kernel tuning", "S5000 memory codegen", "muDNN tuning", "MUSA 算子调优", "Kernel 性能优化"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 已有 MUSA 算子优化

算子调优先校验正确性及请求的边界，覆盖大规模连续输入和非对齐尾部。以原实现为基线，按单变量迭代。候选包括 16 B 向量访存、布局、block 归约、常量特化及索引位宽。实际地址对齐、向量访问边界与标量尾部见 [S5000 访存](references/s5000-memory-codegen.md)。

在相同负载与执行模式下做交替 A/B。净 kernel 计时不把分配、数据拷贝和校验算进事件窗。交付优化源码、反汇编中的指令核验和实测加速报告。

可选做法：按目标评估 muDNN 或已有 GPU 原语，也可通过算法重组减少发射。框架基线若计入 CPU 往返，保留实际同步与复制的口径。用户要求更严的测量时，可复核 TU flags、符号和设备代码，将工作台与原调用条件校准，再做配对重复采样、噪声估计、Graph 或原调用路径复测。当前结果的适用域以实际测到的路径和形状为准。
