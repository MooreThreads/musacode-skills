# 单卡拉起冒烟与超时分诊

先走 [预探测](../workflows/preflight-probe.md) 和 [身份核验](../workflows/identity-verify.md)。复用已适配当前驱动、架构和 Python ABI 的解释器或镜像。核对可见卡数、GPU 利用率、空闲显存与模型实际目录。启动前完成权重落盘和完整性检查。日志分别保留下载、加载、JIT/图捕获、健康就绪、首请求和清场耗时。小模型已经有兼容 Torch 路径且只需一次离线运行、重排或分类冒烟时，用 `torch_musa` 直接推理。任务需要 HTTP 服务时走 SGLang。

| 引擎 | 单卡起点 | 第一个应拿到的证据 | 超时或异常时先查 |
|---|---|---|---|
| `torch_musa` | `timeout -k 5s 60s python3 demos/torch/device_smoke.py`。模型先 `eval()`，在 `torch.inference_mode()` 下以模型支持的精度执行一条真实输入 | 脚本输出 `musa:0` 与已知矩阵乘结果。真实模型再保存任务输出及设备张量 | 驱动与解释器导入错误优先于模型排查。注意力 fused 路径异常且支持 eager 时，只切这一项做对照 |
| SGLang MUSA | 使用已验证兼容的 MUSA 构建，先用本地权重、TP=1、短上下文和一条并发请求 | `/health`、`/v1/models` 别名、真实请求和同卡显存变化 | 日志区分加载、JIT、图捕获和请求。图捕获超时先检查本机帮助中的图开关 |
| ORT-MUSA | 按 [官方索引](ort-musa-official-ref.md) 匹配 wheel、Python 与 SDK 后隔离安装。设 `REPO` 为场景仓根目录，进入可写工作目录，再用 `timeout -k 5s 90s python3 "$REPO/demos/ort-musa/operator_smoke.py"` | 强制关闭 CPU 回退，profile 的实际节点 provider 和同一份输入的 CPU 对照 | `get_available_providers()` 缺 EP 查 wheel 与动态库，建 session 失败查首个不支持的节点。实模双对照按 `musa-ort-bringup`（ORT 技能） 执行 |
| vLLM-MUSA | 从 [S5000 官方指南](https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S5000/) 选择已覆盖模型的发布镜像。对齐驱动、镜像 tag/digest 和本地 CLI 版本 | 日志确认 MUSA 平台、预期卡有显存占用，再核验模型别名和短请求 | KV cache 分配失败先降上下文与并发。支持 `--enforce-eager` 的版本可用它隔离编译与图捕获问题 |

## 文本服务起点

在对应引擎的环境中先执行 `python3 -m sglang.launch_server --help` 或 `vllm serve --help`。设 `MODEL_DIR` 为已核验的本地快照，把 `PORT` 设为空闲端口。以下两个命令各自独立，只运行所选引擎。SGLang 需要多次发请求时，为当前服务保留独立进程组和可追踪的 PID，按 `musa-sglang-lifecycle`（生命周期技能） 在客户端迭代结束后停服。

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

- 有现成模型配方时优先沿用其必需的 dtype、量化与后端。SGLang 的 `fa3`、`flashinfer` 和 Graph 参数受 MUSA 构建版本约束。依本机帮助优先限制 `--cuda-graph-max-bs 16`。冒烟若无需图捕获，可用当前构建支持的 `--disable-cuda-graph` 或分阶段关闭开关替换批大小选项。确认后再调吞吐。vLLM 的 `--enforce-eager` 仅作冒烟起点。
- 单卡冒烟参考预算为冷启就绪 150 秒、单次请求 30 秒，轮询 `/health` 的单探针最多 3 秒。加载前核对配置及所有分片已就绪。超时按最后有进展的阶段分诊：加载查缺件与空间，JIT/图捕获查图批大小或关图，已健康则查 API 参数与响应。冷编译确有进展时结合外层任务预算和停服窗口调整期限。
- 只改请求 prompt 或客户端后处理时，继续向健康服务的同一端口发请求。需要修改服务端模型或启动参数时走 `musa-sglang-lifecycle`（SGLang 生命周期），迭代结束后按其停服步骤清理。
- 就绪后，在第二个终端用同一 `PORT` 执行下列探测。确认 `data[].id` 对应别名，聊天响应有合理内容和终止原因。将请求参数写入 `REQUEST_JSON` 指向的 JSON 文件，`model` 设为 `bringup-smoke`，按任务填入 `messages`、`temperature` 和输出上限。保留服务日志与请求结果用于归因。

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

- **[已实测]** 2026-11-29 Stage 单卡 S5000，Torch 2.9.0.post1，`demos/torch/device_smoke.py` 在 `musa:0` 输出矩阵 `[[2,-1],[6,-1]]`，用时约 6.2 秒。参数化合成分类用时约 8.7 秒，输出 logits `[[8,0],[0,5]]`、类别 `[0,1]`。退出后连续两次观测到显存 `0 MiB` 且无进程。耗时取脚本进程墙钟，适用于这两条轻量探针。
- **[未验证]** 本轮未跑文本服务命令、SGLang 图开关/客户端复用或 ORT 算子探针。150/30 秒为冒烟起步预算，参照 [仓内 T4 样例](../../templates/examples/sglang-serving-example.md) 的历史 S5000 服务耗时。Torch 设备接口见 [torch_musa README](https://github.com/MooreThreads/torch_musa#usage)。SGLang 参数见 [Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) 和本仓 `musa-sglang-lifecycle`（生命周期技能）。vLLM 命令入口见 [vLLM-MUSA Quickstart](https://github.com/MooreThreads/vllm-musa#quickstart) 和 [vLLM serve 参数](https://docs.vllm.ai/en/latest/cli/serve/)。ORT 见 [模型集成](https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/model_integration/)。
- **[已实测]** 历史 S5000 冒烟报告（2026-11-28，`probe3c_infer_parity`、`probe4_cleanup`）记录了 ORT-MUSA MatMul/Add/Relu 融合与 Relu 节点 profile、同源输入数值对照以及清场。记录中的 session provider 列表含 CPU，所以实际节点证据仍须检查。这条记录使用的是历史图及环境。
