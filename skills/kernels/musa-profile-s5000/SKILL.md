---
name: musa-profile-s5000
description: |
  Profile MUSA workloads on MTT S5000 using msys or torch.profiler to pinpoint launch overhead, synchronization stalls, host-device copies, MUSA Graph replay, and kernel bottlenecks.
  在 MTT S5000 上选择 msys 或 torch.profiler 定位 launch 开销、同步阻塞、拷贝、MUSA Graph 回放与 kernel 瓶颈，并决定是否下钻 SOL 分析。
  Triggers: "msys profiler", "S5000 profiling", "torch.profiler MUSA", "MUSA Graph replay", "S5000 性能剖析", "msys 采集"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MTT S5000", "MUSA"]
---

# S5000 推理剖析

按 `musa-perf-tuning`（同窗对照） 先采未插桩墙钟。记录实际入口、代表形状、batch、dtype、时钟条件与热身状态。服务先查客户端到达节奏、队列和实际 prefill/decode batch。客户端没供满时先校准送压。

## 从时间线定位

在授权环境执行 `msys --version`、`msys profile --help`、`msys stats --help` 确认后缀、报表名与导出支持。在仓根执行以下短样例。生产诊断改用实际应用的稳态窗。

```bash
mkdir -p out
msys profile -t musa -o out/eager python3 bench/graph_replay.py --arm eager
msys stats out/eager.msys-rep > out/eager.stats.txt 2>&1
msys export -t sqlite -o out/eager.sqlite out/eager.msys-rep
```

先查 `musa_api_sum`、`musa_gpu_kern_sum` 和 MUSA MemOps 报表，再用时间线关联提交线程、API、设备 stream 与 kernel/copy。

| 信号 | 验证动作 |
|---|---|
| 短 kernel 密集且相邻活动有空洞 | 匹配 launch API、相关 ID 与提交顺序，排查 host 供数、前序同步和设备流依赖。按有效请求数对比 eager/graph 提交次数。 |
| 同步 API 占 Host 大段时间 | 查等待前序 GPU、D2H 或框架主动同步。同一时间区间避免重复计入提交和执行。 |
| MemOps 耗时或数量上升 | 分 H2D/D2H/D2D，核字节、内存类型与设备驻留，交叉验证 CPU 小岛和 op 内部小拷贝。 |
| GPU 忙且少数 kernel 占主导 | 固定 dtype、shape、layout 与实现，转 SoL 查证。 |

对同一稳态窗的跨流 kernel/copy 取时间区间并集，窗口减并集得到观测的 GPU gap。API duration、launch-to-start 和 GPU 执行分别留原值。排除热身、截断和缺事件再解释 gap。Graph 默认按整图显示。如果当前版本支持 `--musa-graph-trace=node`，在独立短诊断窗展开。图中无节点事件时复核采集粒度、权限和完整性。

## Torch 短窗

```bash
mkdir -p out
python3 bench/graph_replay.py --arm eager --trace out/eager.trace.json
```

把样例的短窗写法用于真实 Torch 入口。预热移到 profile 外，活动优先选择实际支持的 `ProfilerActivity.MUSA`，旧版探测 `PrivateUse1`。导出 Chrome trace，交叉查 runtime、设备 kernel/copy 和 CPU op。若有聚合表但没有设备事件，查 activity、后端和采集范围。`self_device_time_total` 用于排序候选算子。全局忙碌时间用设备活动区间并集。

## Kernel SoL 与条件屋顶

从时间线找在真实形状下占时的 kernel，以相同输入和布局重放。先用 `mcu --help` 核选项。具备对应能力时在短重放程序上运行 `mcu --sections SpeedOfLight,LaunchStats -o out/hot.mcu-rep ./repro`。若采集权限、版本或工具冲突中断，保留时间线证据并记录缺项。

- 同时查 kernel 的计算与内存吞吐利用率、实际 DDR/LLC 流量和发射几何。计算和带宽都低时查小网格、并行度、访存延迟和指令依赖。
- 用实际 FLOPs、必要字节和同卡同 dtype 实测带宽/吞吐估算条件屋顶，写明重叠假设、数据驻留和实现。
- SoL 衡量被采 kernel 的内部利用率，端到端的 launch gap、排队和拷贝按时间线入账。最终收益以未插桩 A/A、ABBA 验证。

## 出处与状态

- [已实测] Torch 短窗 在 S5000 上导出 CPU、runtime 和 device kernel 事件。
- [未验证] 本轮 Stage 的 PATH 无 msys/mcu。CLI、采集粒度与计数器依据 [Moore Perf System 用户指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/user_guide/) 和 [Moore Perf Compute 用户指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/user_guide/)。
- [已实测] 历史 S5000 记录验证过客户端供数与实际 batch 对归因的影响，出处为 KB「S5000-SGLang推理优化」深度优化「01_效率账本」与「10_压测口径」。
