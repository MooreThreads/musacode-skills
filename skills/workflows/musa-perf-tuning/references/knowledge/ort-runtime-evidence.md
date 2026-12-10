# ORT 最终图和运行证据

| 现象 | 可查线索 |
|---|---|
| 优化级别改了，融合未出现 | 对照同源的优化图，确认域与 op_type、版本注册、EP 分区、匹配输入的形状/dtype 属性、布局和消费者数量 |
| 图出现融合，执行依旧慢 | 核实际执行次数与 trace，检查双向布局转换、拷贝、kernel 选型和 launch 数 |
| 局部图无 Memcpy，端到端仍慢 | 对照 provider-aware 总图和设备 trace，核实跨 EP H2D/D2H、CPU 小岛、op 内 tiny pageable H2D 与同步空洞 |
| Graph 配了，日志没有 replay | 查当前 wheel、最终符号维度、形状节点/CPU 胶水、capture 安全条件、device IOBinding 和真实日志 |
| Replay 快但输出未变化 | Graph 依赖固定缓冲地址，可用 A→B→A 查输入是否刷新，并以 eager 或 CPU 输出作参考 |

同版本的原图 session 便于比较优化前后的分派与耗时，输入哈希可用于核对两臂工作量。CPU session 可作为数值参考。模型含必要 Host 算子时显式记录实际分派，CPU 回退的数字只代表对应路径。改融合片段时，形状、dtype、布局和动态条件影响等价性。用户要求回滚时可附原命令。

`get_available_providers` 表示 EP 可用候选，`get_providers` 表示 session 名单，节点事件/分派日志显示真正落点。ORT Node profile 的 duration 属于诊断口径，独立设备 trace 可用于设备计时。融合对照需比较同源两臂的 Conv+Relu 融合、实际分派、精度和延迟，并交付可复现命令和清理后显存证据。
