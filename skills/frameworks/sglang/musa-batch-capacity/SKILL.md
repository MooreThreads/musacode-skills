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

| 指标 | 批大小与容量的读数 |
|---|---|
| 吞吐与尾延迟 | 容量扫描在固定语料上扫描不同 batch 的稳态吞吐和延迟。可用 1、2、4、8 粗扫，按目标选择尾延迟和失败指标。批次时延除以 batch 无法得到单请求尾延迟 |
| 设备显存与 allocator | 容量扫描比较峰值显存。`mthreads-gmi` 的固定间隔采样可能漏掉短峰，可注明采样间隔。需解释显存时可查 Torch allocated/reserved 或 SGLang 权重及 KV 池设置 |
| 容量工作点 | 容量扫描在核对同输入的单条和整批输出后，根据吞吐、延迟和显存推荐工作点，并给出复现命令和显存清理记录。邻近点差异过小时可用 `同窗对照` 估噪声 |

## Torch / ORT 离线批处理

在仓根可运行[固定语料样例](scripts/batch_sweep.py)。该脚本用同一组 64 个 FP32 输入，输出含 CPU 参考、每批和整窗时钟。业务测试可替换为用户的语料、权重和入口。

```bash
python3 scripts/batch_sweep.py --engine torch --io host --batches 1 2 4 8
python3 scripts/batch_sweep.py --engine torch --io resident --batches 1 2 4 8
python3 scripts/batch_sweep.py --engine ort --io host --batches 1 2 4 8
```

Torch host 含 H2D/回读，resident 从设备输入到设备输出完成，按目标选择口径。ORT 示例依赖 ONNX、NumPy 和含 MUSA EP 的 ORT，使用动态 batch 的 Host-feed。ORT 设备驻留依赖 `musa-onnx-fusion`，输入和输出均用设备 OrtValue。重导出静态 batch 会改变模型版本。

## SGLang 服务并发

可选的服务压测示例沿用 `musa-sglang-tuning` 的 `out/repro/` 布局。命令一次跑一个并发点，依赖当前版本支持 `--disable-piecewise-cuda-graph`。`MODEL_DIR` 为权重目录，`PORT` 为本次服务的回环端口，`CONCURRENCY` 可取 1、2、4、8。只测速时可省略 `--quality-out` 与 `--semantic-probes`。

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

需要归因时可按并发点记录到达模式、实际 in-flight、服务端 batch、缓存状态或有效输出量。用户要求生成内容对照时可选 token、文本和结束原因，缓存可影响质量窗口。定位某一旋钮的收益时，可固定客户端并发，分别试 `--max-running-requests`、`--mem-fraction-static`、图批上限或 prefill chunk。

## 出处与状态

- Torch FP32 host/resident 的 batch 1/2/4/8 在 S5000 上通过。
- ORT 批扫描和 SGLang 实际服务循环未在当前 MTT S5000 实机运行。接口依据 [ORT Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)、[ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)、[SGLang 压测说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx) 与 [SGLang Native API](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/native_api.mdx)。KB「S5000-SGLang推理优化」深度优化「10_压测口径」提供历史供数瓶颈实测。
