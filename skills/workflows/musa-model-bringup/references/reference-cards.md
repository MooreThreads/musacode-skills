# 模型拉起参考档与已验证适配规则（Reference Cards）

> 本档案汇总 `v0.1.0` 实卡验证与阶段性排障确认的通用适配要点与典型硬阻塞，避免在未知环境重复踩坑。

## 一、环境与下载故障参考

1. **多 GB 大权重防代理读超时**：
   - 并行多分片下载（如默认 `snapshot_download` 多线程）在经出网代理拉取 `>3 GB` 权重时易集体打满链路并同步 ReadTimeout。
   - 可调用 [scripts/mirror_download.py](../scripts/mirror_download.py)（顺序单流 `curl -fSL -sS -C - --speed-time 20 --speed-limit 65536` 先 ModelScope 再 `hf-mirror`）。回退 `snapshot_download` 时可用 `max_workers=2`、`HF_ENDPOINT=https://hf-mirror.com`、`HF_HUB_DISABLE_XET=1` 和 `HF_HUB_ENABLE_HF_TRANSFER=0`。
2. **共享只读目录防全量 `lstat` 卡死**：
   - 整目录 `ls -la` / `find` 可能卡在 `lstat`。可用 `timeout 5` 查精确 `<root>/<org>/<model>`，超时可绕到本地可写目录（`$WORK_DIR` 或 `/tmp`）。
3. **只配了 `HTTPS_PROXY` 未配 `HTTP_PROXY` 的容器网络**：
   - 该环境的素材与 wheel URL 可用 `https://`，样张可取 `https://hf-mirror.com/...`。
4. **隔离依赖安装与 `numpy 1.x` ABI 保护**：
   - 部分容器 `python3 -m venv --system-site-packages` 不可用，可用 `pip install --no-deps --target <tmp_dir>` + `PYTHONPATH`。遇 NumPy 遮蔽时可在本任务目录用 `rm -rf <tmp_dir>/numpy*`，严禁覆盖基础 `numpy 1.26.x` / `torch` / `torch_musa`。
5. **轻量化环境探测防 `SIGSEGV`**：
   - 单进程混导 `torch_musa` + 多个重型 C++ 框架（`sglang` / `timm`）可能触发 `SIGSEGV (rc=-11)`，可用 `importlib.metadata.version(...)` 或独立子进程探测。

## 二、分模型适配档案

| 模型 ID | 引擎 | 已验证问题 | 进程内通用解法 |
|---|---|---|---|
| `timm/efficientvim_m1.e300_in1k` | `torch_musa` | 基础镜像 `timm` 过旧报 `Unknown model (efficientvim_m1)` | `pip install --no-deps --target <tmp> -i https://pypi.tuna.tsinghua.edu.cn/simple "timm>=1.0.31"` 并前置 `PYTHONPATH` |
| `HuggingFaceTB/SmolVLM-500M-Instruct` | `torch_musa` | `transformers 5.x` 弃用旧类；MUSA `torch.bucketize` 缺 `bf16` 支持 | 使用 `AutoModelForImageTextToText`；注入进程内 `torch.bucketize` `bf16→fp32` 垫片 |
| `Xenova/resnet-50` | `ort-musa` | 隔离装包带入新版 `numpy`；ORT 1.23 自动附加 `CPUExecutionProvider` 于 `[1]` | 公网 `OrtMusaV0.27.7` `.whl` 可隔离安装，遇 ABI 冲突可移除本任务目录中的 `numpy*`。历史实测用 `disable_cpu_ep_fallback=1`、profile 与显存，按 `musa-ort-bringup` 选择检查 |
| `google-bert/bert-base-chinese` | `ort-musa` (导出) | `transformers 5.x` 默认 `sdpa` 导出含 `aten::index`；动态轴 `Shape/Gather` 触发严格模式拒收 | 加载可设 `attn_implementation="eager"`，以 `opset_version=17, dynamo=False, dynamic_axes` 导出。严格模式 `disable_cpu_ep_fallback=1` 拒载时，可用 Profiling 区分辅助索引/形状节点与核心 `MatMul` 所在设备 |
| **09 类 SGLang Graph 编译耗时** | `sglang` | 默认 `--cuda-graph-max-bs 256` 捕获 36 组 MUSA Graph 耗 5–6 分钟易 `/health` 超时 | 需要图捕获时可设 `--cuda-graph-max-bs 16`（仅捕 ~5 组），冷编译超时时可按任务预算调整 `--max-wait`（历史用 `600s`） |
| `ibm-granite/granite-3b-code-instruct-2k` | `sglang` | 原生路径静默丢弃 `mlp_bias` 致乱码 | 启动加 `--model-impl transformers --attention-backend triton` |
| `jinaai/jina-embeddings-v2-base-zh` | `torch_musa` | 默认 `sdpa` 加性 ALiBi mask 不兼容且 `fp16` 溢出 `NaN` | 加载设 `attn_implementation="eager"` 与 `torch_dtype=torch.bfloat16` |
| `Qwen/Qwen3Guard-Stream-0.6B` | `sglang` → `torch` | 当前 SGLang 无 `Qwen3ForGuardModel` 实现 | 转 `torch_musa` 原生调用 `stream_moderate_from_ids` |

## 三、已知典型硬阻塞参考（Honest BLOCKED）

- `state-spaces/mamba3-siso-187m`：当前底座无 `Mamba3` 与 `mamba_ssm`，官方 Triton 核依赖 `mtgpu` 后端尚不支持的特性 -> 诚实定性框架/算子硬阻塞，禁止擅自升级基础 `torch`/`transformers`。
- 纯 ONNX 仓库（如仅含 `.onnx` 无 `.safetensors`/PyTorch config）若误选 PyTorch 引擎 -> 应诚实归因并路由到 ONNX Runtime（ONNX Runtime MUSA）。
