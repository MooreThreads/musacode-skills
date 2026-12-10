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

## 从时间线定位

报表名、后缀和导出支持可用 `msys --version`、`msys profile --help`、`msys stats --help`、`msys export --help` 查询。工具退出码 0 只说明工具成功退出，真实 GPU kernel 事件、目标退出码和输出可帮助核实采集是否有效。工具存疑时可用最小样例试采，实际应用可采稳态短窗。支持 `--capture-range` 的版本可用代码标记界定窗口。

```bash
mkdir -p out
msys profile -t musa -o out/eager python3 bench/graph_replay.py --arm eager
msys stats out/eager.msys-rep > out/eager.stats.txt 2>&1
msys export -t sqlite -o out/eager.sqlite out/eager.msys-rep
```

程序聚合可选 `sqlite`，体积通常比 JSON 小，可直接查 `MUPTI_ACTIVITY_KIND_{KERNEL,RUNTIME,MEMCPY,MEMSET}` 与 `StringIds` 等表。Chrome/JSON 可用于时间线可视化。`musa_api_sum`、`musa_gpu_kern_sum`、MUSA MemOps 和时间线可关联提交线程、API、设备 stream 与 kernel/copy。

- `MUSA_LAUNCH_BLOCKING=1` 使发射串行，破坏并发重叠，可能显著拉长墙钟。净收益按原运行模式测量，残缺 trace 只覆盖采到的活动。异步时间线可分析流水重叠和 launch gap，独立同步进程可辅助定位排队等待。新平台或工具版本有疑问时，可同窗比较两种模式的时间与 kernel 数。遇 `msys` 插桩冲突，可尝试 `MUSA_LAUNCH_BLOCKING=1`、缩窄范围、换 `torch.profiler` 或用双时钟。

| 信号 | 验证动作 |
|---|---|
| 短 kernel 密集且相邻活动有空洞 | launch API、相关 ID 和提交顺序可定位 host 供数、前序同步和流依赖。归因到 Graph 时可按请求比较 eager/graph 提交次数。 |
| 同步 API 占 Host 大段时间 | 可查等待前序 GPU、D2H 或框架主动同步。提交和执行重叠时用区间并集。 |
| MemOps 耗时或数量上升 | H2D/D2H/D2D、字节数、内存类型和设备驻留可定位 CPU 小岛或 op 内部的小拷贝。 |
| GPU 忙且少数 kernel 占主导 | 用户需要下钻时，可在相同 dtype、shape、layout 下查 SoL。 |

同一稳态窗的跨流 kernel/copy 取区间并集，窗口减并集得到观测的 GPU gap。API duration、launch-to-start 与 GPU 执行各有不同边界，预热、截断和缺事件会影响解读。Graph 默认按整图显示，支持 `--musa-graph-trace=node` 的版本可用短诊断窗展开。无节点事件时可查采集粒度、权限和完整性。

## Torch 短窗

```bash
mkdir -p out
python3 bench/graph_replay.py --arm eager --trace out/eager.trace.json
```

把样例的短窗写法用于真实 Torch 或服务入口，可参考三条测量经验：
1. **Profiler 进程的影响**。进程打开过 `torch.profiler` 后，MUSA Graph 回放耗时可能持续升高直至进程退出。需要独立净测速时，可使用未启动过 profiler 的进程。不同采集会话的 kernel 总和可能受采集范围影响。
2. **设备时间的重叠**。`key_averages` 中外层父作用域（如框架包装或 `user_annotation`）也携带设备时间，并与子 kernel 重叠。计算时可查叶子 `kernel` / `gpu_memcpy` 与活动并集。总和远大于墙钟时可查重复计数或跨流重叠。无法去重时可按已知覆盖范围解读。
3. **实际服务路径**。SGLang / ORT 与原生 eager 的融合及执行路径可能不同，归因可采真实服务。ORT 的 `record_shapes=True` 通常没有 `input_shapes`，可用 `msys` 的 `musa_gpu_kern_gb_sum` 看 shape/网格分桶。

实际支持的 activity 可用 `ProfilerActivity.MUSA`，旧版可查 `PrivateUse1`。分析稳态时可在 profile 外预热。Chrome trace 可看 runtime、设备 kernel/copy 和 CPU op。只有聚合表时可查 activity、后端与范围。`self_device_time_total` 可用于候选排序，全局忙碌时间取设备活动区间并集。

## Kernel SoL 与条件屋顶

需要下钻时，可从时间线选真实形状下占时的 kernel，用相同输入和布局重放。`mcu --help` 可查版本选项。在具备对应能力的环境可执行 `mcu --sections SpeedOfLight,LaunchStats -o out/hot.mcu-rep ./repro`。采集被权限、版本或冲突阻断时，如实报告已有证据覆盖的范围。

- kernel 的计算与内存吞吐利用率、实际 DDR/LLC 流量和发射几何可用于归因。计算和带宽都低时，可查小网格、并行度、访存延迟和指令依赖。
- 条件屋顶可用实际 FLOPs、必要字节和同卡同 dtype 实测带宽/吞吐估算，结论取决于重叠假设、数据驻留和实现。
- SoL 衡量被采 kernel 的内部利用率，端到端的 launch gap、排队和拷贝按时间线入账。净收益取未插桩窗口，小幅差异可用 `同窗对照` 估噪声。

## 出处与状态

- `Torch 短窗` 在 S5000 上导出 CPU、runtime 和 device kernel 事件。
- 本次任务 MTT S5000 的 PATH 无 msys/mcu。CLI、采集粒度与计数器依据 [Moore Perf System 用户指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/user_guide/) 和 [Moore Perf Compute 用户指南](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/user_guide/)。
- 补充的 `msys` 异步与同步比较、SQLite 查询、插桩冲突处理和 `torch.profiler` 计时方法来自离线资料，未在当前 MTT S5000 重跑全链路。
- 历史 S5000 记录验证过客户端供数与实际 batch 对归因的影响，出处为 KB「S5000-SGLang推理优化」深度优化「01_效率账本」与「10_压测口径」。
