# MUSA Graph 捕获与回放证据

单张图适用于固定形状、dtype、stride 和设备，捕获依赖输入、中间和输出的稳定地址，以及 graph 和缓冲的生命周期。shape 变化可匹配对应的图或走 eager。

1. 在 side stream 热身，建立主流和热身流依赖。捕获时只执行可捕获的设备操作。把初始化、主机读回、`.item`、打印张量值、基于主机取值的分支、外部 I/O 和隐式同步移出捕获体。
2. 用 `torch.musa.MUSAGraph` 与 `torch.musa.graph(graph, stream=stream)` 捕获。每次在回放流用 `static_input.copy_(new_input)` 刷新原缓冲，再 `graph.replay`。跨流写入时建立事件依赖。下一次回放会覆盖缓冲，输出需要保留时先消费或复制。
3. 怀疑陈旧输出时，可用不同预期输出的 A→B→A，对照 eager 或 CPU 结果。同步和 CPU 读回在捕获区外。用户关注冷启或容量时，可补测 capture、首次 replay 或显存。
4. 捕获失败可缩到单 shape 和单流定位不兼容 op。陈旧输出可查指针替换、遗漏刷新、流顺序和旧输出引用。遇 `invalid device ordinal` 检查物理卡映射和逻辑设备实参。
5. ORT 图依赖当前 wheel、设备 IOBinding 和固定输入输出地址。SGLang 启动日志、实际 batch 和 shape 可辅助判断图覆盖或 eager 回退；需要时可查`musa-profile-s5000`。

## 出处与状态

- `自测样例` 的 side-stream、固定输入刷新、原生 replay、A→B→A 和未插桩对照在单张 S5000 通过。入口参考 [torch_musa 官方仓](https://github.com/MooreThreads/torch_musa)。
- 本次任务未跑 ORT 和 SGLang 的图链路。ORT 约束出处为 KB「OrtMusa产品化版本迭代」MUSAGraph 调研「03_MUSA_Runtime_Graph_API参考」和 [ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)。SGLang 形状及回退依据 KB「S5000-SGLang推理优化」深度优化「01_效率账本」。

## 变长文本用静态长度桶

依据变长输入调优交接（2026-11-29）、[torch_musa 图接口](https://github.com/MooreThreads/torch_musa) 和上方已实测的固定形状刷新方式。

1. 可选长度桶如 128、256、512，取能容纳实际输入的最小桶。批大小、dtype、设备和布局也属于静态形状约束。超过最大桶可走 eager，或返回契约允许的长度错误。
2. 每桶独立持有一张 Graph 和固定地址的输入、`attention_mask`、模型需要的位置张量及输出缓冲。整桶数据按模型约定的 pad token、填充方向和 mask 语义构造，并在各自静态缓冲上热身、捕获。需要衡量分桶成本时可记录 capture 时间或显存。
3. 在回放流用 `copy_` 刷新完整输入和 mask，覆盖填充尾部。按模型契约同步刷新位置索引等随请求变化的张量。按当前请求的有效长度和 mask 消费输出。跨轮保留结果时，在同一流上先做 `.clone`。跨流消费者等待回放或拷贝完成事件。复用同一桶时串行保护拷入、回放和输出消费。
4. 用户要求严谨正确性证据时，可按需对照同桶和跨桶的 eager 输出。选预期结果不同的输入做 A→B→A，可检查尾部、mask、缓冲归属和长短切换。保留的 `.clone` 可用于核对旧输出是否被覆盖，也可查桶边界、超长路由或数值误差。
