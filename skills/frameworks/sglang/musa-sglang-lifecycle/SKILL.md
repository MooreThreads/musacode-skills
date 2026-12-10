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

# 技能 5：SGLang 推理服务全生命周期拉起、健康探测与停服清场

## 适用场景
使用 SGLang 启动 OpenAI 兼容推理服务及端到端请求验证。小模型单次离线运行或重排、分类冒烟优先走 `musa-pytorch-bringup`（Torch 直跑），以省去服务冷启和图捕获。

## 全生命周期 5 步走
1. **预探测与权重镜像就绪**：按 `技能 1 & 2` 确认 `sglang` 可用与空闲显存；先用 `HF_ENDPOINT=https://hf-mirror.com` → ModelScope 将模型完整下载到本地目录，再给服务传入本地模型目录（避免起服卡在长时间无日志联网）。
2. **MUSA 环境变量与后端分诊**：
   - 必备环境变量：`export MUSA_LAUNCH_BLOCKING=0 MUSA_ENABLE_LLC_OPT=1 VLLM_PATCH_MUSA_CUSTOM_OPS=1 SGLANG_MUSA_DISABLE_TILELANG_DEEPGEMM_PREPROCESS=1` 及 `export no_proxy="127.0.0.1,localhost,::1"` `NO_PROXY="$no_proxy"`（防本机 HTTP 请求误走代理）；
   - 标准单卡参数参考：`--attention-backend fa3`、`--sampling-backend flashinfer`、`--chunked-prefill-size -1`、`--disable-radix-cache`；单卡冒烟先用当前构建帮助确认 `--cuda-graph-max-bs 16`，或选支持的 graph 关闭开关。Embedding 服务核对 `--is-embedding`、`--disable-piecewise-cuda-graph`；
   - 若原生不支持或遇 Graph/Dynamo 限制，按实测或 [knowledge/pitfalls-20.md](references/pitfalls.md) 类 08/09 切 `--model-impl transformers`、`--attention-backend triton` 或 `--disable-cuda-graph`。
3. **动态端口以独立会话启动并记录进程组 PID**：挑空闲端口（避免写死冲突端口），以独立进程组（`setsid` / `start_new_session=True`）启动并把日志重定向到临时文件。
4. **健康探测 + 真实 API 请求验真（严禁只测 `/health` 就停！）**：
   - 本机请求绕开代理，轮询 `http://127.0.0.1:<port>/health` 返回 HTTP 200；
   - 按任务发送真实请求（`/v1/chat/completions`、`temperature=0` 连发两遍核验一致性、`finish_reason`/`usage`，或 `/v1/embeddings`、流式 SSE、多模态看图对比），记录请求耗时与响应摘要。
   - **[未验证]** 服务已健康、仅改请求 prompt 或客户端解析时，保留同一进程组、端口和模型别名，连续重发请求并保留原始响应。客户端改动不触发冷启。修改权重、后端或图开关时才按服务生命周期重新初始化。出处为 [SGLang 请求文档](https://docs.sglang.io/docs/basic_usage/send_request) 与 [单卡冒烟](references/engine-quickstart.md)。
5. **优雅停服（预留 60–75s MUSA coredump 窗口）并确认显存归 `0 MiB`**：
   - MUSA 进程收到 `SIGTERM` 后可能走崩溃诊断等待 ~60–70s 才释放干净，停服等待窗口不要低于 `180s`；
   - 仅按自身进程组向 `pgid` 发 `killpg(..., SIGTERM)`，超时后再 `SIGKILL` 同组；**严禁执行 `pkill python` / `killall`**；
   - 最后运行 `mthreads-gmi` 验证目标卡已用显存回到 `0 MiB`。

## 出处与覆盖范围

- **[已实测]** [仓内 T4 样例](templates/sglang-report-example.md) 记录了 S5000 上服务冷启 97.17 秒、真实 HTTP 请求和停服归零。
- **[未验证]** 本轮未重跑 SGLang。图批大小、图开关及后端组合按安装构建的 `--help` 和 [SGLang 参数文档](https://docs.sglang.io/docs/advanced_features/server_arguments) 选择。按 [单卡冒烟](references/engine-quickstart.md) 记录加载、编译/图捕获、就绪和首请求检查点。
