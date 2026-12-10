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

[测量与判定](references/measurement.md)给出工作量、字节、计时和屋顶口径。输入以用户指定的负载、算子符号和实际路径为准。

## SOL 上限分析

从算子路径和负载计算 `F` 与 `Q`，用同卡实测峰值和空发时间给出算力、带宽、空发三项预算及优化空间。给可复算账本、独立对照日志和显存清理记录。例如用超过缓存的同类 copy 估计 DRAM 分母，用同精度同单元的独立累加器估计算力分母。独立对照可选改变 R/W、算术强度或依赖链。实测参照不足时，结论写明假设与缺测项。

## mcc IR 与设备汇编分析

用实际构建的架构、宏、include 和优化参数导出目标符号的 LLVM IR 和设备汇编，见[架构与编译证据](references/architecture.md)。结合实测耗时与单变量对照定位写合并、寄存器和占用率瓶颈，给结论和复现命令。可通过改变写布局、累加器数或 block 几何隔离变量。

可选做法：用户需要计数器或更细诊断时，可对独立 microbench、单测或最小二进制采集 `mcu`，并用少量发射确认采到了目标符号。工具版本间选项有差异，部分版本缺 `--sections`、`--metrics`、`--export-pfm` 或 `--force-overwrite`。可用 `mcu --version`、`mcu --help`、`mcu --list-sections` 和 `-k 'regex:<子串>'` 查找能力和过滤目标。多版本共存时，目标版 `mcu.sh` wrapper 可补齐运行库注入路径，避免静默漏采。

- 有 `--export-pfm` 时可采集 `.mcu-rep` 后在归档目录运行 `mcu --export-pfm --export-report=<rep>`，CSV 落在 `<cwd>/<pid>/GPU0/`。异常退出若怀疑二进制损坏，可用 `file` 和非零大小核对，必要时重编。
- 非特权容器挂载非 0 号物理卡时可能报计数器无法建立硬件连接。可查设备权限和设备映射，向运维建议将目标设备节点映射到容器内索引 0。不擅自更改容器特权配置，采集阻塞如实记录。
- `Compute Throughput %` 是局部发出效率。可结合 `Memory/DDR/LLC Throughput`、`Mem Pipes Busy`、`LaunchStats` 区分算力、带宽和延迟受限。双低可看活跃 warp × 每 warp ILP、向量化 load 和循环展开。二进制资源与 launch 几何也可估算占用率上限。
- Profiler 可能改变耗时。计数器可附版本、symbol、调用数、grid/block、资源占用、原始字段、单位和来源，缺失字段如实标明。
- `mcu` 版本差异、两阶段导出、二进制完好复核与三态判读来自离线文档，本次任务未重跑全流程采集。

## Roofline 瓶颈定位

用同卡实测 `B_ref` 和 `P_ref`、一致的字节口径绘制多档尺寸的点与屋顶。大尺寸接近匹配带宽支持带宽受限，高强度且实测接近对应算力上限支持算力受限，小尺寸贴近空发地板且随规模变化小支持发射受限。证据不足时写明。交付可复算依据与同卡显存归零记录。

可选做法：需要区分延迟、并发与发射空隙时，可改算术量或访存量，核查结果消费和最终代码，避免测到被消除的工作。也可用支持 GPU 和 API 事件的系统 trace（如先查 `msys --help`），注明窗口、单位、排队与重叠。报告可参考[模板](templates/report-template.md)。
