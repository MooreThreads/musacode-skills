# 流、布局与精度的迁移检查

## 流、事件与缓冲区寿命

- 在设备分支中创建同设备的 `torch.musa.Stream(device=device)`。用 `with torch.musa.stream(producer):` 排队生产操作，生产完成位置用 `ready = producer.record_event` 标记。消费流先 `consumer.wait_event(ready)`，再在其 stream context 内排队读。若生产者还读取调用方刚在原流生成的输入，生产流也要先等待原流相应事件。
- 单独处理跨流内存寿命。可持有所有输入、视图及中间张量直至消费事件完成。如需提前释放，可核对当前版本支持的 `Tensor.record_stream(consumer)`，或在释放前在分配流上排队等待最后一个消费事件。事件的等待方向是「下一次使用或释放方等待上一次使用方」。
- 在业务约定的 host 回传边界调用消费事件的 `synchronize`，再读 CPU 输出。若接口返回异步 GPU 输出，把依赖交给下一条消费流。全设备同步可用于诊断，原入口的流语义仍按原约定。扩展侧若疑似跑到默认流，可检查 device guard 和当前流取法。
- 遇到偶发等待错误，可用不同输入连续调用、复用缓冲区或设备时间线定位。比较耗时时，相同的 shape、stride、dtype、预热次数和同步边界有助于解释差异。
- 用户要求两种计时口径时，可同时记录设备事件和 host 墙钟。设备侧在首条异步操作前、最后一条消费操作后记录启用计时的事件，用流间等待串起依赖，完成后读 `start.elapsed_time(end)`。主机侧用 `time.perf_counter` 从首次异步拷贝或流提交前计到末次 `torch.musa.synchronize` 或覆盖所有依赖的完成事件同步返回。墙钟含 host 提交及等待开销，是否包含初始化、CPU 输入准备及读回取决于测量边界。

2026-11-29 MTT S5000 的 `verify-on-card.log` 覆盖生产流与消费流的事件依赖、非连续切片的两个变体、pinned H2D、FP16 autocast/FP32 累积及上述双计时。

出处是 [torch_musa v2.7.1 流与事件实现](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/core/stream.py) 和 [PyTorch record_stream 文档](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html)。后者描述分配器语义，目标栈对该接口的行为取决于实装版本。

## 非连续输入

- 视图构造位置影响原布局语义。排查错读时，可从同一连续基底取转置或带步长、非零偏移的切片，对照 `shape`、`stride`、`storage_offset`、dtype 或连续副本。不同的行列值和切片外哨兵有助于暴露错读。
- `view` 需要兼容的 stride。`reshape` 或局部 `contiguous` 可能复制，影响别名、原地写和输出布局。扩展只支持连续输入时，可按原接口约定拒绝或复制。
- 连续输入正确、切片异常时，可用相同版本、dtype 和算子按实际 stride 缩小问题。某个 S5000 构建中，batch=1 的非紧凑视图在带维度的 max 和 argmax 上返回过错值与错索引。

视图规则出处是 [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)。

历史实测经验，仅覆盖实测的 torch_musa 2.9.0.post1+0217ad8 与输入条件。

## AMP 与数值对拍

- 沿用原 autocast 域、目标 dtype、禁用 autocast 的子区间和最终累积 dtype。MUSA 可用 `with torch.amp.autocast("musa", dtype=torch.float16):`。精度存疑时可查看中间与最终 dtype，或固定权重、输入、预处理和模型模式做 FP32 对照。
- 参考按任务选取，见[证据口径](evidence-gates.md)。需要诊断误差时，可查看 shape、有限性、`atol`、`rtol`、最大绝对误差和超阈数，也可回 host 后以更高精度求差。离散输出可以直接比较。
- 自定义 op 的 dtype 分派异常时，可在实际 AMP 域观察输入和权重。目标版的 autocast 注册若不支持 MUSA，可在包装层按激活 dtype 选取已准备的匹配权重，在扩展入口断言 dtype，或用 eager 结果辅助排查。

异步流与低精度迁移建议检查事件等待、张量寿命和低精度上下文，用固定输入实跑对拍，并交付改动源码和验证结果。

通用方法出处是共享库 `musa-cpu-parity`、[PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) 与 [torch_musa v2.7.1 autocast 实现](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/core/amp/autocast_mode.py)。

历史实测经验，范围为实测的 2.7.1。
