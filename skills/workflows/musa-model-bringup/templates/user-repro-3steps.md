# 三段式复现模板（无资源池假设）

> 所有交付给终端用户的复现说明必须包含以下 3 段，且在用户自有 S5000 上复用已准备的本地权重和输入，需联网的下载步骤单独标出：

## 第 1 段 · 环境检查与隔离依赖准备
- 先运行 `mthreads-gmi` 与 `python3 --version`；
- 按探测结果决定：复用已有兼容环境，或用 `venv --system-site-packages` / `pip install --target` 安装本模型所需的独立依赖（若需安装 ONNX Runtime MUSA，贴出官方公网 S5000 `.whl` 与 `SHA256SUMS` 校验下载命令及 `"numpy<2"` 保护约束）。

## 第 2 段 · 镜像优先获取公开模型与样张
```sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
# 若 hf-mirror 不可用，切换 ModelScope 公开下载命令兜底；外部抓取统一用 https://
```
列出最小必需下载命令与文件校验方式（不引用内部挂载路径）。

## 第 3 段 · 单命令拉起、防假绿校验与清理
给出完整独立的可执行脚本或服务启停 + 请求校验命令，包含：
- 设备实测检查与误差/输出判据断言；
- 起服任务末尾显式按 PID 优雅停服并确认 `mthreads-gmi` 归零命令。

**[已实测] 参数传递约定。** 所有交付脚本通过命令行参数或明确的环境变量接收模型目录和输入。下面的 `MODEL_DIR`、`INPUT` 由用户设置为当前 目标 MUSA 主机 上的实际路径。交付时将 `run_once.py` 换成随报告提供的脚本名，命令中保留变量和引号。

```sh
: "${MODEL_DIR:?Set MODEL_DIR on the 目标 MUSA 主机}" "${INPUT:?Set INPUT on the 目标 MUSA 主机}"
test -e "$MODEL_DIR" && test -e "$INPUT" &&
  python3 run_once.py --model-dir "$MODEL_DIR" --input "$INPUT"
```

出处为 [模型卡复现](../references/workflows/card-reproduce.md) 所列 2026-11-29 MTT S5000 合成分类脚本。
