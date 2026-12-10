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

1. 复用已有服务配方，冻结模型 revision、tokenizer、dtype、生成参数、prompt 集、输出 token 预算和到达模式。记录较长请求的上下文上限及真实卡可用内存。对每个配置用专有端口和自己启动的进程组，先等健康再发实际请求。确认有非空、合理 token 序列。
2. 用下方命令在同一 目标 MUSA 主机 和解释器中读完启动器与压测器的帮助。用启动日志和请求响应核对实际生效参数。固定其他选项，先 C1 确认语义，再以 C4 等小梯度找拐点，监控 served batch、在途/队列、失败、显存和长尾。
3. 按瓶颈选一个候选：

| 旋钮 | 证据 |
|---|---|
| attention backend | 启动/相位日志和 trace 中实际 backend。固定 dtype、mask 和输入长度，按请求对比 token |
| `--cuda-graph-max-bs` | 名称以版本为准。分别核 prefill/decode 的捕获和请求实际 batch 覆盖。建立捕获成本/显存预算 |
| `--mem-fraction-static` | 从实际总显存、权重和 KV token 池估算安全余量。启动日志核 max token 容量，记录 OOM、拒绝与尾延迟 |
| chunked prefill | 固定长短混合负载，统计实际 chunk 和队列，联看 TTFT p95、TPOT 和吞吐 |
| radix cache | 复用与不复用两类输入，固定冷/暖策略、真实 prefix 长度并核 cache-hit 计数。按用例分别报数 |
| TP/DP | 单卡固定 1。多卡效率问题交给有对应拓扑和授权的实验，保留单卡结果 |

4. [服务指标](references/service-metrics.md) 规定计算口径。用实际发送时间、服务端 batch 和失败计数核对负载。每臂完成未插桩计时后，在 **同一活臂停服前** 做下方的确定性输出对照。图回放或缓存路径需要插桩时另取短诊断窗，计时样本使用未插桩窗口。
5. ABBA 同时检查质量、吞吐、尾延迟和显存余量。按下方步骤查这一臂的进程组和显存，清场完成再起下一臂。

## 版本与冷启预算

[未验证] S5000 调优交接（2026-11-29）记录，piecewise CUDA graph 的编译可能触发 `FailOnRecompileLimitHit: recompile_limit reached with fullgraph=True`，使服务子进程退出。常规参数调优先在两臂固定禁用分段图，专门验证分段图时才把它作为变量。先核目标版本的实际拼写。SGLang [v0.5.10 参数定义](https://github.com/sgl-project/sglang/blob/v0.5.10/python/sglang/srt/server_args.py) 使用 `--disable-piecewise-cuda-graph`。只有启用开关的版本保持该开关关闭，新版按帮助中的 prefill 图开关设置。

```sh
python3 -m sglang.launch_server --help && python3 -m sglang.bench_serving --help
```

[未验证] 同一交接给出的全量 CUDA Graph capture 冷启参考为 3–5 分钟。健康探测起步用 `--ready-timeout 360`，依据权重加载、`--cuda-graph-max-bs` 和捕获日志加预算。分列加载、捕获、首次健康响应及请求窗口。压测预算覆盖预热、计时和质量窗口。

## 每臂的一次冷启

[未验证] 依据本仓服务样例、2026-11-29 调优补充和公开接口。设定已核对的权重目录 `MODEL_DIR`、回环端口 `PORT` 和本次臂名 `ARM`，每次实验使用新的证据目录。以下示例使用上文已确认支持的禁用分段图参数。 本仓服务与负载样例 · [SGLang Native API](https://docs.sglang.io/docs/basic_usage/native_api)

在 `out/repro/semantic-probes.json` 中准备一个含 1–2 个对象的 JSON 数组。每个对象用 `prompt` 写一道极短问答或算术题，约定只返回简短答案，用 `expected` 写确定的答案文本。各臂使用同一份输入，按去除首尾空白后的文本判定。脚本在同一活臂上以 `temperature=0`、最多 16 个新 token 发出这些请求。

```sh
mkdir -p out/repro
cp samples/run_local_service.py samples/sglang_load.py samples/metrics.py out/repro/
python3 out/repro/run_local_service.py --port "$PORT" --ready-timeout 360 --load-timeout 180 -- \
  python3 -m sglang.launch_server --model-path "$MODEL_DIR" --host 127.0.0.1 \
    --port "$PORT" --tp-size 1 --disable-piecewise-cuda-graph -- \
  python3 out/repro/sglang_load.py --port "$PORT" --case graph --mode timing \
    --concurrency 4 --requests 16 --output-tokens 16 --quality-out "out/$ARM.quality.json" \
    --semantic-probes out/repro/semantic-probes.json \
  > "out/$ARM.log" 2>&1
```

各臂用相同 prompt、token 预算、`temperature=0` 和 EOS 策略，按请求 ID 对照质量 JSON 中的 `token_ids`、`text` 与 `finish_reason`。同时检查 `semantic_checks` 的预期答案与实际答案，捕捉 token 一致但内容退化的结果。质量窗口在本臂计时后生成，独立于性能样本。需要冷缓存质量证据时，在同一活臂安排等价的缓存初态，再按一致顺序取样。每臂只起服一次。

将实际执行的压测脚本、辅助脚本与可交付输入随成果放入 `out/`。从交付目录出发，REPRO.md 中以相对路径引用这些文件，并将权重目录、端口等依赖写成参数。

[未验证] 根据 S5000 调优交接，容器代理可使 `sglang.bench_serving`、`requests`、`urllib` 或 `curl` 发往回环地址的请求出现 `ProxyError`。本仓启动器对两个子进程设置无代理环境，负载样例用直连 `HTTPConnection`。直接使用其他客户端时保留同样的环境边界，例如探测健康端点：

```sh
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  curl --noproxy 127.0.0.1 --fail "http://127.0.0.1:$PORT/health"
```

[未验证] 依据 [清场脚本](scripts/run_local_service.py) 与 S5000 调优交接。脚本通过 `start_new_session=True` 按 `setsid` 语义启动前台服务，日志中的 `service_pgid` 同时是其会话 ID。退出、失败或超时时先回收发压组，再对服务的 `-PGID` 发 TERM，等最多 5 秒，仍存在则发 KILL 并等待退出。手工起服时也用 `setsid`，保存实际 PGID 后按同一顺序操作。下一臂前用 `ps -s "$PGID" -o pid=,pgid=,args=` 核对本会话为空，尤其核查 `sglang::detokenizer` 和 `multiprocessing.resource_tracker`。已记录的子进程 PID 用 `ps -p "$PID"` 复查，再用 `mthreads-gmi` 核对目标卡两次为 0 MiB。
