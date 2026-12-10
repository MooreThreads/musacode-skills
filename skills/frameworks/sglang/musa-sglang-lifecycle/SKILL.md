---
name: musa-sglang-lifecycle
description: |
  Launch, health-check, verify OpenAI-compatible endpoints, and cleanly tear down SGLang inference servers on MUSA GPUs with zero residual VRAM.
  在 MUSA GPU 上完成 SGLang 推理服务的全生命周期拉起、健康探测、真实 API 验真与停服显存清零。
  Triggers: "SGLang MUSA", "SGLang server launch", "SGLang health check", "SGLang 启动服务", "SGLang 停服清场"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: sglang
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# SGLang 推理服务起停

用于 参考样例、参考样例 和服务类模型卡。小模型单次离线运行、重排和分类可参考 `musa-pytorch-bringup`。

## 服务任务规范的验收与交付

- 参考样例、参考样例 均默认关闭图捕获。验收后按启动的进程立即停服，用 `mthreads-gmi` 核实显存归零。
- 参考样例 查 `http://127.0.0.1:<port>/health` 返回 HTTP 200，验证真实 `/v1/embeddings` 请求的向量效果，交付源码与启停复现脚本。
- 参考样例 发一组真实端到端请求，对照预期校验客户、产品、诉求三个 JSON 字段，交付可复现客户端与启停脚本。

## 启动参数与排查

- 本地权重可避免启动期间联网等待，见 `镜像预取`（`HF_ENDPOINT=https://hf-mirror.com`、ModelScope）。MUSA 启动环境参考：

```sh
export MUSA_LAUNCH_BLOCKING=0 MUSA_ENABLE_LLC_OPT=1
export VLLM_PATCH_MUSA_CUSTOM_OPS=1 SGLANG_MUSA_DISABLE_TILELANG_DEEPGEMM_PREPROCESS=1
export no_proxy="127.0.0.1,localhost,::1" NO_PROXY="127.0.0.1,localhost,::1"
```

- 单卡可参考 `--attention-backend fa3`、`--sampling-backend flashinfer`、`--chunked-prefill-size -1`、`--disable-radix-cache`。关闭图捕获可查当前构建的 `--disable-cuda-graph` 和分阶段开关，例如 `--disable-piecewise-cuda-graph`。需要图捕获时可用 `--cuda-graph-max-bs 16` 限批。Embedding 启动可用 `--is-embedding`。
- 原生不支持或遇 Graph/Dynamo 限制时，可参考 [常见故障 08/09](references/pitfalls.md)，选 `--model-impl transformers`、`--attention-backend triton` 或 `--disable-cuda-graph`。
- 需要脚本化起停时，可以用空闲端口和独立进程组（`setsid` / `start_new_session=True`），记录 PID 并重定向日志。可复用 [单卡起点](references/engine-quickstart.md) 的请求命令。
- 请求按任务选择 `/v1/chat/completions`、流式 SSE 或多模态接口。需要排查一致性时可用 `temperature=0` 重发，并参考 `finish_reason` / `usage`，图文对照见 `输出探针`。
- 只改 prompt 或客户端解析时可直接复用健康服务的同一进程组、端口和模型别名。变更权重、后端或图开关通常需要重启。出处为 [SGLang 请求文档](https://docs.sglang.io/docs/basic_usage/send_request) 与 [单卡冒烟](references/engine-quickstart.md)。
- MUSA 进程收到 `SIGTERM` 后可能走崩溃诊断，约 60–70 秒才释放干净。出现该现象时可预留 180 秒等待。

- 仅按自身进程组向 `pgid` 发 `killpg(..., SIGTERM)`，超时后再 `SIGKILL` 同组；**严禁执行 `pkill python` / `killall`**；

## 出处与覆盖范围

- [仓内 参考样例 样例](templates/sglang-report-example.md) 记录了 S5000 上服务冷启 97.17 秒、真实 HTTP 请求和停服归零。
- 本次任务未重跑 SGLang。图批大小、图开关及后端组合按安装构建的 `--help` 和 [SGLang 参数文档](https://docs.sglang.io/docs/advanced_features/server_arguments) 选择。冷启分段排查见 [单卡冒烟](references/engine-quickstart.md)。
