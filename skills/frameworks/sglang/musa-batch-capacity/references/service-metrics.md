---
title: 服务性能指标与容量
source: SGLang 延迟阶梯与流式语音推理测量@2026-11-28
---

# 服务性能指标与容量

| 指标 | 计算 |
|---|---|
| TTFT | 单请求发送至第一个实际输出 token，单位 ms。空角色事件、SSE heartbeat 跳过 |
| TPOT | （末 token 时刻 − 首 token 时刻）÷（输出 token 数 − 1），单位 ms/token。少于两个 token 时记不适用 |
| 请求吞吐 | 成功请求数 ÷ 有效压测窗 s。分列 failures、timeouts、短输出 |
| 输出 token 吞吐 | 窗内成功请求输出 token 总量 ÷ 窗长 s，注明是否含预热、在途排空和输入 token |
| RTF | 处理耗时秒数 ÷ 音频秒数。写清编码、传输及排队边界 |
| 运行负载 | 请求并发与实际 prefill/decode batch 分列，附活跃、排队和缓存分布 |

按请求统计 p50/p95，保留原始请求与配置绑定。使用真实 token ID 或服务返回计数，报告流式帧合并带来的时间分辨率。非流请求报告完整请求时延。固定 max tokens、终止条件、输入语料、并发与到达模式。短/长请求混合、缓存冷/热、同步/异步客户端各按自身口径比较。

容量工作点同时满足吞吐、尾延迟、失败率和实际峰值显存。日志出现较高活跃 batch 才能用并发结果解释高负载行为。区分客户端排队、连接和解析、服务端队列、prefill 计算、decode 和输出搬运。单批前向参照按运行时 batch 的分布和 graph/attention 配置取样，服务 overlap 时不能视为上界。

llama.cpp 的离线 prompt/decode bench 和 HTTP 服务用不同边界。核对工具 output token 计数、同步边界和 server 实际工作点，跨模式只报告同口径派生值。
