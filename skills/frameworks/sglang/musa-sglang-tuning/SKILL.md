---
name: musa-sglang-tuning
description: |
  Optimize SGLang serving throughput, TTFT, TPOT, and VRAM headroom on MUSA GPUs with parameter verification and paired A/B benchmarking.
  在已跑通的 MUSA SGLang 推理服务上核对参数生效，系统调优吞吐、TTFT、TPOT 与显存边界。
  Triggers: "SGLang tuning MUSA", "TTFT TPOT optimization", "SGLang throughput", "SGLang 参数调优", "SGLang 性能优化"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: sglang
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# SGLang 参数选择

## 参数与实际命中

| 旋钮 | 证据 |
|---|---|
| attention backend | 启动/相位日志或 trace 可显示实际 backend。怀疑输出变化时可对齐 dtype、mask 和输入长度，按请求比 token |
| `--cuda-graph-max-bs` | 参数名随版本变化。需要分析图覆盖时可查 prefill/decode 的捕获、实际 batch 与显存成本 |
| `--mem-fraction-static` | 权重、KV token 池和实际总显存可用于估算余量。启动日志可查 max token 容量，容量诊断可结合 OOM、拒绝与尾延迟 |
| chunked prefill | 长短混合负载可用于定位 chunk 与队列影响，按目标选 TTFT、TPOT 或吞吐 |
| radix cache | 需要隔离缓存影响时可对照复用与不复用的前缀，结合实际前缀长度和 cache-hit 计数解读 |
| TP/DP | 单卡配置为 1。多卡效率取决于实际通信拓扑，实验需有对应资源授权 |

[服务指标](references/service-metrics.md)说明 TTFT、TPOT 和吞吐。发送时间、实际 batch 与失败数可用于区分客户端供数、排队与引擎容量。C1/C4 可用于小并发对照。

## 版本与冷启预算

S5000 实测记录，piecewise CUDA graph 的编译可能触发 `FailOnRecompileLimitHit: recompile_limit reached with fullgraph=True`，使服务子进程退出。常规服务调优可默认关闭图捕获。遇到该报错或需缩短冷启时，SGLang [v0.5.10 参数定义](https://github.com/sgl-project/sglang/blob/v0.5.10/python/sglang/srt/server_args.py) 提供 `--disable-piecewise-cuda-graph`。只有启用型开关的版本可保持该开关关闭，新版可查帮助中的 prefill 图开关。

```sh
python3 -m sglang.launch_server --help && python3 -m sglang.bench_serving --help
```

同一交接给出的全量 CUDA Graph capture 冷启参考为 3–5 分钟。样例 `--ready-timeout 360` 可按权重加载、`--cuda-graph-max-bs` 和捕获日志调整。分析冷启瓶颈时可拆开加载、捕获、首次健康响应和请求窗。如果选用额外质量窗口，`--load-timeout` 也覆盖这段请求。

## 每臂的一次冷启

依据本包服务脚本与公开接口。典型样例可用 Qwen/Qwen3-Embedding-0.6B，在单次起服内用固定语料比较 batch=1/8 的客户端延迟、吞吐和向量精度，停服后核显存归零并交付复现脚本。下面是按臂重启的生成服务示例，适用于用户要比较启动参数时。`MODEL_DIR` 是权重目录，`PORT` 是回环端口，`ARM` 是输出文件标记。示例依赖本版本支持禁用分段图参数。`本仓服务与负载样例` · [SGLang Native API](https://docs.sglang.io/docs/basic_usage/native_api)

示例含可选的 `--quality-out` 和 `--semantic-probes`。要检查短答案时，`out/repro/semantic-probes.json` 用含 1–2 个对象的 JSON 数组，`prompt` 是简短问答，`expected` 是期望答案。脚本去除首尾空白后比较文本，在同一服务上以 `temperature=0`、最多 16 个新 token 取样。只测速时可省略这两个参数。

```sh
mkdir -p out/repro
cp scripts/run_local_service.py scripts/sglang_load.py scripts/metrics.py out/repro/
python3 out/repro/run_local_service.py --port "$PORT" --ready-timeout 360 --load-timeout 180 -- \
  python3 -m sglang.launch_server --model-path "$MODEL_DIR" --host 127.0.0.1 \
    --port "$PORT" --tp-size 1 --disable-piecewise-cuda-graph -- \
  python3 out/repro/sglang_load.py --port "$PORT" --case graph --mode timing \
    --concurrency 4 --requests 16 --output-tokens 16 --quality-out "out/$ARM.quality.json" \
    --semantic-probes out/repro/semantic-probes.json \
  > "out/$ARM.log" 2>&1
```

这个生成服务样例在同一活臂计时后、停服前取质量样本。需要确定性生成对照时，可保持 prompt、token 预算、`temperature=0` 和 EOS 策略一致，按请求 ID 对照 `token_ids`、`text`、`finish_reason` 或 `semantic_checks`。需要冷缓存质量证据时，可对齐各臂缓存初态和取样顺序。

需要独立复跑包时，可参考 `REPRO.md` 的目录与参数写法。

## 回环代理与进程归属

根据 S5000 调优交接，容器代理可使 `sglang.bench_serving`、`requests`、`urllib` 或 `curl` 发往回环地址的请求出现 `ProxyError`。本仓启动器对两个子进程设置无代理环境，负载样例用直连 `HTTPConnection`。其他客户端遇到回环代理错误时，可用以下命令探测健康端点。

```sh
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  curl --noproxy 127.0.0.1 --fail "http://127.0.0.1:$PORT/health"
```

依据 [清场脚本](scripts/run_local_service.py) 与 S5000 实测经验。脚本通过 `start_new_session=True` 按 `setsid` 语义启动前台服务，日志中的 `service_pgid` 同时是其会话 ID。退出、失败或超时时先回收发压组，再对服务的 `-PGID` 发 TERM，等最多 5 秒，仍存在则发 KILL 并等待退出。手工起服可用 `setsid` 留下自有 PGID，清理只针对本任务启动的进程。`ps -s "$PGID" -o pid=,pgid=,args=` 可查本会话残留，包括 `sglang::detokenizer` 和 `multiprocessing.resource_tracker`，`ps -p "$PID"` 可查已记录的子进程。服务调优结束须用 `mthreads-gmi` 核对停服后的同卡显存，排查残留时可重复采样。
