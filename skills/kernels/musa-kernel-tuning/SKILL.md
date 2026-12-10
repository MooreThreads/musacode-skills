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

## 先选最小路径

从原路径的真实 shape、调用次数、设备事件与性能目标入手。过 muDNN-first 检查，依次核实际安装版是否有原语、已有 GPU 算子/等价视图能否复用、能否用算法重组减少发射、库支持域是否可与通用路径组合。若选手写实现，记下限制与选型理由。框架存在 CPU 往返时把边界同步和复制计入参考路径。

## 工作台三门

| 门 | 验收 |
|---|---|
| 同源 | 核对源修订、TU flags、架构、精确已实例化符号和设备代码摘要。独立样例使用指定可执行基线及原调用契约 |
| 正确性 | 比参考和基线输出，涵盖尾部、空输入、对齐/非对齐、退化维度与通用路径。检查已激活的快速路径及守卫。保留负对照 |
| 校准 | 在工作台重现实际调用条件及账本的同一个反事实。按调用次数和同窗去核对差值；有真实作用域账本时默认相对差 ≤10%，接近零时用预先确定的绝对门。只有独立样例时，将同形状同包络的独立基线复测用于校准，并记录范围 |

## 迭代和归档

1. 选择一个可证伪的瓶颈假设。检查布局/合并访存、对齐与向量化、block 归约、热点常量特化、索引位宽、寄存器与并发。将新分支的适用域与通用路径写进源码，并用命中证据核验。
2. 把分配、数据拷贝与校验放在计时外。净运行做同窗、交替、至少 5 组配对 A/B，记录每组、p50 和噪声门。比较同一计算与同一执行模式；需要 Graph 时单列 graph 开关对照。若收益落在噪声内，保留基线并交实测数据。
3. 有原调用者时回嵌验证目标路径，确认旧路径只在承诺的 fallback 域出现。检查实际形状、stream、长时复跑与尾部，计算实际收益及工作台收益的兑现比。只具备算子样例时，结论写为该样例上实测。
4. 按 报告 交源码、正确性、设备、性能和清理。对保留方案记单位收益及风险，对被否决实验留首个反证。
