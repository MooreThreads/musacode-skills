---
name: musa-batch-capacity
description: |
  Sweep batch size and request concurrency under fixed workload and accuracy guardrails to find the optimal throughput, tail-latency, and VRAM operating point on MUSA.
  在固定工作量与精度护栏下扫描批大小或并发数，选取吞吐、尾延迟和显存同时满足目标的工作点。
  Triggers: "batch size sweep", "concurrency capacity test", "SGLang load test", "批大小压测", "并发容量扫描"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: sglang
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 单卡批处理与容量工作点

1. 用 `musa-environment-check`（单卡探测） 记录环境及空闲读数，冻结输入、顺序、dtype、工作量、精度线和超时/OOM/显存预算。先从 1、2、4、8 找拐点，再缩小梯度。
2. 每点独立启动、预热和测量。记录有效 samples/s 或 tok/s、请求或批次 p50/p95、成功数、短输出/失败数与显存。批次时延除以 batch 无法得到单请求尾延迟。
3. 分列设备显存和框架 allocator。用 `mthreads-gmi` 在相同诊断窗按固定间隔采样，注明样本峰值、间隔与阶段，记录 Torch allocated/reserved 或 SGLang 权重/KV 池配置。设备采样可能错过短峰。
4. 剔除未过质量、错误率、p95 或显存预算的点。若另一点吞吐不低、显存和尾延迟都不高且至少一项更优，剔除被支配点。选满足服务目标且有显存余量的点，按 `musa-perf-tuning`（A/A 与 ABBA） 在生产样本上复测相邻候选。

## Torch / ORT 离线批处理

在仓根用 [固定语料样例](scripts/batch_sweep.py)。每批配置处理同一组 64 个 FP32 输入，保留全量 CPU 对照、每批和整窗时钟。合成负载验证口径，业务点使用自己的语料、权重和入口。

```bash
python3 samples/batch_sweep.py --engine torch --io host --batches 1 2 4 8
python3 samples/batch_sweep.py --engine torch --io resident --batches 1 2 4 8
python3 samples/batch_sweep.py --engine ort --io host --batches 1 2 4 8
```

Torch host 含 H2D/回读，resident 从设备输入到设备输出完成。ORT 需要 ONNX、NumPy 和含 MUSA EP 的 ORT，示例用动态 batch 的 Host-feed。测设备驻留先按 `musa-onnx-fusion`（ORT 审计） 在两臂绑定设备 OrtValue，核分派、缓冲地址、完成边界和回读精度。静态 batch 改形状需要重导出时，单列模型版本变化。

## SGLang 服务并发

[未验证] 按 `musa-sglang-tuning`（SGLang 单臂工作流） 核对实际参数和预算，准备 `out/repro/` 下的脚本与语义输入。以下命令一次运行一个并发点，示例假定实际版本支持 `--disable-piecewise-cuda-graph`。设置 `MODEL_DIR` 为权重目录，`PORT` 为任务独占的本地端口，`CONCURRENCY` 依次取 1、2、4、8。

```bash
python3 out/repro/run_local_service.py --port "$PORT" --load-timeout 180 -- \
  python3 -m sglang.launch_server --model-path "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT" --tp-size 1 --max-running-requests 8 \
    --disable-piecewise-cuda-graph -- \
  python3 out/repro/sglang_load.py --port "$PORT" --case graph --mode timing \
    --concurrency "$CONCURRENCY" --requests 40 --output-tokens 16 --warmup-requests 16 \
    --quality-out "out/concurrency-$CONCURRENCY.quality.json" \
    --semantic-probes out/repro/semantic-probes.json \
  > "out/concurrency-$CONCURRENCY.log" 2>&1
```

每个点内单列送压到达模式、真实 in-flight、服务端 batch、缓存状态和有效输出量。对齐同一活臂计时后留下的生成 token、文本与结束原因，记录质量窗口的缓存初态。改 `--max-running-requests`、`--mem-fraction-static`、图批上限或 prefill chunk 时固定客户端并发，逐项扫描。

按 `musa-sglang-tuning`（每臂的一次冷启） 核对进程组清场与目标卡显存，再起下一点。

## 出处与状态

- [已实测] Torch FP32 host/resident 的 batch 1/2/4/8 在 S5000 上通过。固定工作量和精度门依据 SOP「定向模型性能攻坚」基线与交付包约定。
- [未验证] ORT 批扫描和 SGLang 实际服务循环未在当前 Stage 实机运行。接口依据 [ORT Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)、[ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)、[SGLang 压测说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx) 与 [SGLang Native API](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/native_api.mdx)。KB「S5000-SGLang推理优化」深度优化「10_压测口径」提供历史供数瓶颈实测。
