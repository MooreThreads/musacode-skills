# 流、布局与精度的迁移检查

## 流、事件与缓冲区寿命

- 在设备分支中创建同设备的 `torch.musa.Stream(device=device)`。用 `with torch.musa.stream(producer):` 排队生产操作，生产完成位置用 `ready = producer.record_event()` 标记。消费流先 `consumer.wait_event(ready)`，再在其 stream context 内排队读。若生产者还读取调用方刚在原流生成的输入，生产流也要先等待原流相应事件。
- 单独处理跨流内存寿命。可持有所有输入、视图及中间张量直至消费事件完成。必须提前释放时，核对当前版本支持的 `Tensor.record_stream(consumer)`，或在释放前在分配流上排队等待最后一个消费事件。事件的等待方向是「下一次使用或释放方等待上一次使用方」。
- 在业务约定的 host 回传边界调用消费事件的 `synchronize()`，再读 CPU 输出。若接口返回异步 GPU 输出，把依赖交给下一条消费流。全设备同步可用于诊断，验证原入口时恢复其流语义。扩展侧核对设备 guard 和当前流取法，尤其检查绑定是否把外部流工作提交到了默认流。
- 首轮检查生产流、消费流和事件的实际身份，用不同输入连续调用并制造复用压力。数值通过后检查同一设备上的时间线，观察等待依赖及 host 同步的位置。比较耗时要固定 shape、stride、dtype、预热次数和同步边界。

- 异步拷贝或多流验证要同时记录两种毫秒值。设备侧在首条异步操作之前及最后一条消费操作之后记录启用计时的事件。用流间等待把工作连成同一条完成链。主机侧在第一次异步拷贝或流提交前启动 `time.perf_counter()`，在末次 `torch.musa.synchronize()` 或覆盖所有依赖的完成事件 `synchronize()` 返回后停止。完成后读 `start.elapsed_time(end)`。墙钟包括 host 提交及等待开销。报告注明是否计入初始化、CPU 输入准备及结果读回。

[已实测] 2026-11-29 MTT S5000 的 `verify-on-card.log` 覆盖生产流与消费流的事件依赖、非连续切片的两个变体、pinned H2D、FP16 autocast/FP32 累积及上述双计时。

[未验证] 出处是 [torch_musa v2.7.1 流与事件实现](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/core/stream.py) 和 [PyTorch record_stream 文档](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html)。后者描述分配器语义，目标栈对该接口的行为须验。

## 非连续输入

- 保持原视图构造位置。可从同一连续基底分别在两端取转置或带步长且偏移非零的切片，记录 `shape`、`stride()`、`storage_offset()` 与 dtype，以连续副本作诊断对照。用不同的行列值和切片外哨兵让错读可见。
- `view` 需要兼容的 stride。可接受复制的边界才改用 `reshape` 或局部 `contiguous()`，并复测别名、原地写和输出布局。原生扩展若只支持连续输入，明确在契约或入口加检查，按接口约定决定拒绝还是局部复制。
- 遇到连续对、切片错，先按同版本、同 dtype、同一算子与实际 stride 缩小问题。比如某个 S5000 构建中，batch=1 的非紧凑视图在带维度的 max 和 argmax 上返回过错值与错索引，检查值和索引两个字段。

[未验证] 视图规则出处是 [PyTorch Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)。

[已实测] 上述归约现象出处是 KB《torch_musa 对 batch1 切片视图做 max 或 argmax 会静默算错》，仅覆盖笔记中的 torch_musa 2.9.0.post1+0217ad8 与输入条件。

## AMP 与数值对拍

- 先以相同权重、输入、预处理及模型模式走 FP32，定位设备和实现差异。再恢复原 AMP 域、目标 dtype、禁用 autocast 的子区间和最终累积 dtype。目标版核对 `with torch.amp.autocast("musa", dtype=torch.float16):`。在真实入口记录至少一个受 autocast 影响的中间 dtype 和最终 dtype，按输出分项判定。
- 参考按证据等级选原 CUDA 同精度结果或可解释的 CPU 功能参考。浮点检查 shape、有限性与应用容差，写出 `atol`、`rtol`、最大绝对误差和超阈数。张量先回 host 再以更高精度求差。索引、掩码、告警和计数逐元素比较。
- 自定义 op 的输入和权重 dtype 要在真实 AMP 域观察。若目标版的 autocast 注册不支持 MUSA，可在包装层按激活 dtype 选择匹配的已准备权重，并在扩展入口断言 dtype。用 eager 结果校验该分支。

[未验证] 通用方法出处是共享库 `musa-cpu-parity`、[PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) 与 [torch_musa v2.7.1 autocast 实现](https://github.com/MooreThreads/torch_musa/blob/v2.7.1/torch_musa/core/amp/autocast_mode.py)。

[已实测] 自定义 op 注册限制来自 KB《torch_musa 2.7.1 不能给 musa 注册 autocast，custom op 的 fp16 权重要自己按输入选》，范围为笔记中的 2.7.1。
