---
title: ORT 最终图、运行证据和精度门
source: ORT 图优化对齐与 MUSA Graph 方法@2026-11-28
---

# ORT 最终图和运行证据

| 现象 | 检查项目 |
|---|---|
| 优化级别改了，融合未出现 | 对照同源的优化图，确认域与 op_type、版本注册、EP 分区、匹配输入的形状/dtype 属性、布局和消费者数量 |
| 图出现融合，执行依旧慢 | 核实际执行次数与 trace，检查双向布局转换、拷贝、kernel 选型和 launch 数 |
| 局部图无 Memcpy，端到端仍慢 | 对照 provider-aware 总图和设备 trace，核实跨 EP H2D/D2H、CPU 小岛、op 内 tiny pageable H2D 与同步空洞 |
| Graph 配了，日志没有 replay | 查当前 wheel、最终符号维度、形状节点/CPU 胶水、capture 安全条件、device IOBinding 和真实日志 |
| Replay 快但输出未变化 | 固定缓冲地址，A→B→A 更新输入并逐轮核对独立 CPU/基线参考，再比快慢 |

同一个版本从原图构造两个 session，记录每臂输入样本哈希，禁静默回退，并查真实分配及运行显存。CPU session 是数值参考。模型含必要的 Host 算子时显式记录白名单和耗时，先确认是否符合任务要求。可疑自定义融合先做只读匹配，拟替换段必须保留输入和输出的形状、dtype、数值、布局及动态条件。为外部融合验证现有生产 matcher 能表达候选区域。跨可变长度路径、存在分支或额外消费者的改写先用可证伪的小图试验，需图遍历语义时交给引擎。保留原模型回滚命令。

`get_available_providers()` 表示 EP 可用候选，`get_providers()` 表示 session 名单，节点事件/分派日志显示真正落点。ORT Node profile 的 duration 属于诊断口径，设备时间用独立采集。证据包含优化图节点表、运行次数、设备归属、输出与端到端墙钟。
