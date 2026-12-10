# 参考样例 示例交付报告：`Qwen/Qwen3-Embedding-0.6B`（SGLang MUSA 向量推理服务）

- **模型 ID / 任务规范**：`Qwen/Qwen3-Embedding-0.6B`（OpenAI 兼容 `/v1/embeddings`）
- **执行引擎与设备**：SGLang (`sglang.launch_server`, `--is-embedding`) | `musa:0`（MTT S5000 单卡）
- **来源与镜像路径**：优先检查本地缓存；无缓存时优先经 ModelScope / `hf-mirror`（`HF_ENDPOINT=https://hf-mirror.com`, `HF_HUB_DISABLE_XET=1`）下载
- **防假绿与精度校验结论**：
  - **服务健康与实卡显存**：`/health` 返回 `HTTP 200`；服务存活期间 `mthreads-gmi` 观测 `sglang::scheduler` + `sglang::detokenizer` 共占用 `63005 MiB / 81920 MiB`。
  - **真实 API 请求验证**：向 `/v1/embeddings` 实发 3 句语义对照请求（总消耗 `45` prompt tokens），返回 `1024` 维有限向量（无 NaN）：
    - 同义句余弦相似度：`0.85335`
    - 无关句余弦相似度：`0.33288`
    - 语义区分度 Margin：`+0.52047`
  - **停服与显存归零**：按启动记录精确 `PID` 优雅发送 `SIGTERM`（等待 `6.07s` 完全退出），复核 `mthreads-gmi` 显示 `0MiB(81920MiB)` 与 `No running processes found`。
- **耗时统计**：服务冷启动 `97.17s` | 批量 `/v1/embeddings` 请求耗时 `6.439s` | 优雅停服 `6.07s`。

---

## 可选复现参考（自有 S5000）

### 第 1 段 · 环境检查与依赖确认

```bash
mthreads-gmi
python3 --version
python3 - <<'PY'
import importlib.metadata as md
for pkg in ("torch", "torch_musa", "sglang", "transformers"):
    print(pkg, md.version(pkg))
PY
```

### 第 2 段 · 镜像优先获取公开模型

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
# 若环境中已装 modelscope，建议优先使用 modelscope.snapshot_download("Qwen/Qwen3-Embedding-0.6B") 提速
```

### 第 3 段 · 单命令拉起、API 实测与按 PID 停服归零

```bash
python3 musa-sglang-lifecycle`（`scripts/serve_and_verify.py`） \
  --model Qwen/Qwen3-Embedding-0.6B \
  --mode embedding
mthreads-gmi | head -20
```
