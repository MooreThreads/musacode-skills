---
name: musa-kernel-analysis
description: |
  Analyze a single MUSA kernel using Speed-of-Light (SOL) bounds, mcu hardware counters & IR inspection, or Roofline modeling with reproducible evidence.
  对单个 MUSA Kernel 执行 SOL 理论上限分析、mcu 硬件计数器/IR 审计或 Roofline 瓶颈建模，输出可复算的计算、访存与时钟证据。
  Triggers: "MUSA kernel analysis", "SOL analysis", "mcu profiler", "Roofline MUSA", "MUSA 算子分析", "mcu 计数器"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 单算子分析

先读 [测量与判定](references/measurement.md)。冻结输入、启动参数、dtype、编译参数和精确符号。先运行健康 smoke，再取无插桩事件和同步墙钟。若一个算子含多次 launch，单 kernel 和整个算子的时间分别标记。

## SOL 分析

1. 按源码、shape 和最终路径列 `F`、必需字节、当前实现字节与可选实测字节。逐项核读写比例、活跃元素、累加 dtype 和 tile 实际工作量。
2. 在同卡同窗测匹配的参照。copy 用超过缓存的同类读写探针，算力用同精度同单元的独立累加器或用户已验证的微基准。小 shape 记录同窗空发地板。参照不充分时给条件下界和缺的测量。
3. 分别计算计算、带宽与地板，报告 `t_dev / T_roof`、假设和区间。独立改变 R/W、算术强度或依赖链挑战结论。达到物理边界的结论要有账本对齐与独立反证两项证据。

## mcu 计数器与 IR 分析

1. 在目标 MUSA 主机查看本机 `mcu --help`、版本和 section 列表。选择过滤及导出选项，只抓目标符号与少量发射。对支持 `-k` 的构建，可从 `mcu -k 'regex:probe_transpose' -o probe.mcu-rep ./build/op-probe transpose 4096 4096 1` 起步。按实际帮助确认收集范围与导出格式。
2. 报告 profiled 调用数、symbol、grid/block、寄存器、共享内存、可用 occupancy、访存和 stall 字段。每项带工具版本、原始字段、单位和来源。缺失项明确写 unavailable。可由二进制资源或 launch 几何给上限估算，或者加同变量对照。
3. 用 [架构与编译证据](references/architecture.md) 对齐 IR/汇编符号与 flags。循序检验访存合并、spill、依赖链和活跃 warp。用改变访存布局、独立累加器数或 block 几何的单变量对照证伪。保留对照前后净事件时间，计数器时间单列。

## Roofline 分析

1. 选择 DRAM 或已验证的缓存层，给出该层实测 `B_ref` 与同 dtype/执行单元 `P_ref`，复算 `I`、脊点、实测吞吐和包络。列单位和原始窗口。
2. 比对大/小 shape、等字节改算术量、等算术改访存量，按现象选一组独立对照。必要时分开跑保留结果消费的取数、算术、共享内存 staging 变体。变体逐一核查最终代码，防止测到死代码。
3. 大 shape 若接近匹配带宽且布局变化可解释差距，支持 Memory-bound。高强度且算术变化主导才支持 Compute-bound。小 shape 贴近空发地板、放大工作量前耗时近乎恒定时，支持 Launch-bound。若依赖延迟、并发不足或证据互相冲突，则按实际证据写 latency-limited、mixed 或 inconclusive。
4. 要区分 launch gap 与 device execution 时选单独的系统 trace。使用本机支持的 GPU 和 API 事件导出，图表标注原始窗口、单位、排队时间及重叠。合成展示与采样数据分别标明。

输出 [报告](templates/report-template.md) 和可从净环境复跑的命令。计数器缺失时仍可交付已验证的假设，精确区分已证、推测和阻塞。
