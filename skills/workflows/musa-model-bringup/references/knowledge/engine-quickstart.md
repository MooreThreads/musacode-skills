# 单卡拉起冒烟与超时分诊

复用与驱动、架构和 Python ABI 兼容的解释器或镜像。环境不明时可用 [MUSA 探测](../workflows/preflight-probe.md)，模型或目录不明时可用 [身份核验](../workflows/identity-verify.md)。不抢卡。小模型单次离线、重排或分类可用 `torch_musa` 直跑，HTTP 服务可用 SGLang。

| 引擎 | 单卡起点 | 可用检查 | 超时或异常时可查 |
|---|---|---|---|
| `torch_musa` | `timeout -k 5s 60s python3 musa-pytorch-bringup`（`demo/device_smoke.py`）`。真实模型可用 `eval` 和 `torch.inference_mode` 运行样例输入 | 合成探针输出 `musa:0` 与已知矩阵乘结果。模型任务按要求核对实际输出与张量设备 | 导入报错可查驱动与解释器。fused 注意力异常时可切 eager 做对照 |
| SGLang MUSA | 兼容的 MUSA 构建、本地权重、TP=1、短上下文和一条并发请求 | `/health`、`/v1/models` 别名、真实请求、同卡显存变化可按任务选用 | 日志可区分加载、JIT、图捕获和请求。图捕获超时可查本机帮助的图开关 |
| ORT-MUSA | [官方索引](ort-musa-official-ref.md) 提供 wheel、Python 与 SDK 匹配关系。设 `REPO` 为仓根，在可写目录可运行 `timeout -k 5s 90s python3 "$REPO/demos/ort-musa/operator_smoke.py"` | 合成脚本自带禁用 CPU 回退、节点 provider 检查和 CPU 对照。实模任务按 `musa-ort-bringup` 查核心节点，并按任务需求做同源对照 | `get_available_providers` 缺 EP 可查 wheel 与动态库，建 session 失败可查首个不支持的节点 |
| vLLM-MUSA | [S5000 官方指南](https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S5000/) 提供模型对应镜像。可按驱动、镜像 tag/digest 与 CLI 版本选用 | 平台日志、目标卡显存、模型别名与短请求可按需检查 | KV cache 分配失败可降上下文与并发，`--enforce-eager` 可隔离编译与图捕获问题 |

## 文本服务起点

从以下起点选择所需引擎。设 `MODEL_DIR` 为本地快照、`PORT` 为空闲端口。构建参数不明时可查 `python3 -m sglang.launch_server --help` 或 `vllm serve --help`。有关独立进程组、PID 和本任务停服，见 `musa-sglang-lifecycle`。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m sglang.launch_server \
  --model-path "$MODEL_DIR" --served-model-name bringup-smoke \
  --host 127.0.0.1 --port "$PORT" --tp-size 1 \
  --context-length 2048 --max-running-requests 1 --mem-fraction-static 0.75 \
  --cuda-graph-max-bs 16
```

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout -k 75s 210s vllm serve "$MODEL_DIR" --served-model-name bringup-smoke \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 --gpu-memory-utilization 0.75 --enforce-eager
```

- 现成模型配方中的 dtype、量化和后端按任务采用。SGLang 的 `fa3`、`flashinfer` 和 Graph 参数受 MUSA 构建版本约束。支持图捕获时可用 `--cuda-graph-max-bs 16` 限制批大小。参考样例、参考样例 默认关图，按构建使用 `--disable-cuda-graph` 或分阶段关闭开关替换示例中的批大小参数。vLLM 的 `--enforce-eager` 是可选冒烟起点。
- 单卡冒烟参考预算为冷启就绪 150 秒、单次请求 30 秒、单次 `/health` 探针 3 秒。超时可按阶段排查。加载期可查缺件和空间，JIT / 图捕获阶段可查批大小和关图开关，已健康时可查 API 参数与响应。冷编译仍有进展时，可按任务时限和停服窗口调整等待。
- 只改 prompt 或客户端后处理时可向健康服务的同一端口继续发请求。改服务端模型或启动参数可参考 `musa-sglang-lifecycle`。
- 可按任务选择下列请求。聊天请求把 JSON 写入 `REQUEST_JSON` 指向的文件，`model` 设为命令里的 `bringup-smoke`，其余字段按样例填入。需要排障时可保存日志和响应。

```bash
: "${REQUEST_JSON:?Set REQUEST_JSON to the request file on the 目标 MUSA 主机}"
BASE="http://127.0.0.1:$PORT"
curl --noproxy '*' -fsS --max-time 3 "$BASE/health"
curl --noproxy '*' -fsS --max-time 5 "$BASE/v1/models"
curl --noproxy '*' -fsS --max-time 30 "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @"$REQUEST_JSON"
```

## 出处和实测状态

- 2026-11-29 MTT S5000 单卡 S5000，Torch 2.9.0.post1，`musa-pytorch-bringup`（`demo/device_smoke.py`） 在 `musa:0` 输出矩阵 `[[2,-1],[6,-1]]`，用时约 6.2 秒。参数化合成分类用时约 8.7 秒，输出 logits `[[8,0],[0,5]]`、类别 `[0,1]`。退出后连续两次观测到显存 `0 MiB` 且无进程。耗时取脚本进程墙钟，适用于这两条轻量探针。
- 本次任务未跑文本服务命令、SGLang 图开关/客户端复用或 ORT 算子探针。150/30 秒为冒烟起步预算，参照 [仓内 参考样例 样例](../../templates/examples/sglang-serving-example.md) 的历史 S5000 服务耗时。Torch 设备接口见 [torch_musa README](https://github.com/MooreThreads/torch_musa#usage)。SGLang 参数见 [Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) 和本仓 `musa-sglang-lifecycle`。vLLM 命令入口见 [vLLM-MUSA Quickstart](https://github.com/MooreThreads/vllm-musa#quickstart) 和 [vLLM serve 参数](https://docs.vllm.ai/en/latest/cli/serve/)。ORT 见 [模型集成](https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/model_integration/)。
- 历史 S5000 冒烟报告（2026-11-28，`probe3c_infer_parity`、`probe4_cleanup`）记录了 ORT-MUSA MatMul/Add/Relu 融合与 Relu 节点 profile、同源输入数值对照以及清场。记录中的 session provider 列表含 CPU，所以实际节点证据仍须检查。这条记录使用的是历史图及环境。
