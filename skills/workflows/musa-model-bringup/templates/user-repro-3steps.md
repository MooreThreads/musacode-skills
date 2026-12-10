# 用户自有 S5000 可选三段式复现模板

> 需要从头复现时可参考以下三段。已有兼容环境或已下载资产可以直接复用。

## 第 1 段 · 环境检查与隔离依赖准备
- 环境不明确时可运行 `mthreads-gmi` 与 `python3 --version`。
- 缺依赖时可用 `venv --system-site-packages` 或 `pip install --target`。ORT-MUSA 的公开 S5000 `.whl` 与 `SHA256SUMS` 见 [官方索引](../references/knowledge/ort-musa-official-ref.md)。NumPy 约束见 [依赖隔离](../references/knowledge/extra-deps-tiers.md)。

## 第 2 段 · 镜像优先获取公开模型与样张
```sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
# 若 hf-mirror 不可用，可用 ModelScope。仅配 HTTPS_PROXY 时使用 https://。
```
下载命令可参考 [预取说明](../references/knowledge/mirror-prefetch.md)（不引用内部挂载路径）。

## 第 3 段 · 运行与验证
复现脚本展示任务要求的验证。参考样例/参考样例 复现脚本包含启停，验收后按本任务的 PID 停服，用 `mthreads-gmi` 确认归零。

**参数传递示例。** 可通过命令行参数或环境变量传模型目录和输入。下面用 `MODEL_DIR`、`INPUT` 表示当前目标 MUSA 主机上的实际路径，`run_once.py` 表示实际交付脚本。

```sh
: "${MODEL_DIR:?Set MODEL_DIR on the 目标 MUSA 主机}" "${INPUT:?Set INPUT on the 目标 MUSA 主机}"
test -e "$MODEL_DIR" && test -e "$INPUT" &&
  python3 run_once.py --model-dir "$MODEL_DIR" --input "$INPUT"
```

出处为 [参考配置复现](../references/workflows/card-reproduce.md) 所列 2026-11-29 MTT S5000 合成分类脚本。
