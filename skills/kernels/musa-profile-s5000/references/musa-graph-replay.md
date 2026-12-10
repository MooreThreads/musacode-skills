---
title: MUSA Graph 捕获与回放证据
source: torch_musa 官方仓、ORT MUSA Runtime Graph API 资料与本仓实测
---

# MUSA Graph 捕获与回放证据

在 eager 稳定的一组固定形状、dtype、stride 和设备上先建一张图。为输入、中间和输出保留稳定地址，持有 graph 及其缓冲。shape 桶变化时命中对应图或做显式 eager 回退。

1. 在 side stream 热身，建立主流和热身流依赖。捕获时只执行可捕获的设备操作。把初始化、主机读回、`.item()`、打印张量值、基于主机取值的分支、外部 I/O 和隐式同步移出捕获体。
2. 用 `torch.musa.MUSAGraph()` 与 `torch.musa.graph(graph, stream=stream)` 捕获。每次在回放流用 `static_input.copy_(new_input)` 刷新原缓冲，再 `graph.replay()`。跨流写入时建立事件依赖。下一次回放会覆盖缓冲，输出需要保留时先消费或复制。
3. 对不同预期输出的 A→B→A 逐次验真实结果，检查独立 eager/CPU 参考和有限性。同步和 CPU 读回在捕获区外，只在口径所需的完成边界等待。分别报告首次 capture、首次 replay、稳态、显存。
4. 区分捕获与回放错误。缩到单 shape 和单流找最小不兼容 op。陈旧输出先查指针替换、遗漏刷新、流顺序及下游保留旧引用。遇 `invalid device ordinal` 检查物理卡映射和逻辑设备实参。
5. ORT 按已装 wheel 的图能力与 device IOBinding，固定输入输出地址及拷贝边界。SGLang 用服务启动日志、实际 batch/shape 查图覆盖，并记录 eager 回退。必要时用 `musa-profile-s5000`（时间线） 核 graph launch 和设备活动。

## 出处与状态

- [已实测] 自测样例 的 side-stream、固定输入刷新、原生 replay、A→B→A 和未插桩对照在单张 S5000 通过。入口参考 [torch_musa 官方仓](https://github.com/MooreThreads/torch_musa)。
- [未验证] 本轮未跑 ORT 和 SGLang 的图链路。ORT 约束出处为 KB「OrtMusa产品化版本迭代」MUSAGraph 调研「03_MUSA_Runtime_Graph_API参考」和 [ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)。SGLang 形状及回退依据 KB「S5000-SGLang推理优化」深度优化「01_效率账本」。

## 变长文本用静态长度桶

[未验证] 依据变长输入调优交接（2026-11-29）、[torch_musa 图接口](https://github.com/MooreThreads/torch_musa) 和上方已实测的固定形状刷新方式。分桶与填充后的模型语义需要单独验证。

1. 选少量长度桶，例如 128、256、512，取容纳实际输入的最小桶。批大小、dtype、设备和布局也属于静态形状约束。超过最大桶时走 eager 或返回契约允许的长度错误，保存该次路由。
2. 每桶独立持有一张 Graph 及固定地址的输入、`attention_mask`、模型需要的位置张量和输出缓冲。按模型约定的 pad token、左右填充和 mask 语义构造全桶数据，在各自静态缓冲上热身、捕获，单列各桶 capture 时间及显存。
3. 在回放流用 `copy_()` 刷新完整输入和 mask，覆盖填充尾部。按模型契约同步刷新位置索引等随请求变化的张量。按当前请求的有效长度和 mask 消费输出。跨轮保留结果时，在同一流上先做 `.clone()`。跨流消费者等待回放或拷贝完成事件。复用同一桶时串行保护拷入、回放和输出消费。
4. 逐请求比对对应 eager 的有效输出。先用不同内容、不同长度但命中同桶的 A→B→A 检查尾部和 mask 刷新，再以跨桶 A→B→A 检查缓冲归属和长短切换。A、B 的期望输出须不同，第一份 A 的 clone 在后续回放后仍须等于原参考。覆盖桶边界及超长路由，核对形状、有限性、业务精度和越界错误。
