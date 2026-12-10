# 运行期依赖分层与无污染隔离规范

> 核心原则：**绝不修改基础环境已安装的核心二进制包**（`torch`、`torch_musa`、`numpy` 基础版本、`sglang`）。任何新引入包均通过隔离目录完成。

## 依赖分层认知（来自千模实践归纳）
- **Tier 0（~80% 模型零额外依赖）**：仅依赖基础 `torch` / `torch_musa` / `transformers` 即可直跑，只需探测后直接启动。
- **Tier 1（高频低冲突纯 Python 工具包）**：如 `timm`、`open-clip-torch`、`ftfy`、`sentencepiece`、`einops`、`onnx`、`protobuf`、`flatbuffers`、`coloredlogs`。
- **Tier 2（版本分叉或领域专项栈）**：需钉住特定旧/新版 `transformers`（如 `4.57.x` vs `5.x`）或语音/视觉三方栈（`librosa`、`soundfile`、`av` 等）。

## 隔离安装两条安全分支（按环境探测选路）

### 分支 A：`python3 -m venv` + `pip` 可用（用户标准 S5000 / 完整 venv 环境）
```sh
python3 -m venv --system-site-packages /tmp/mc_iso_venv
/tmp/mc_iso_venv/bin/pip install --no-cache-dir \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-deps <wheel_or_pkg>
# 若需补纯 Python 依赖，务必带 numpy<2 约束：
/tmp/mc_iso_venv/bin/pip install --no-cache-dir \
  -i https://pypi.tuna.tsinghua.edu.cn/simple "numpy<2" <pure_py_deps>
```

### 分支 B：受限容器缺失 `ensurepip` 或 `python3 -m venv` 返回非零（实测常见）
```sh
mkdir -p /tmp/mc_pydeps
python3 -m pip install --no-cache-dir --no-deps --target /tmp/mc_pydeps <wheel_or_pkg>
python3 -m pip install --no-cache-dir --target /tmp/mc_pydeps \
  -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 20 --retries 2 "numpy<2" <pure_py_deps>
# pip --target 即使加 "numpy<2" 也常顺带写入 numpy-1.26.x；务必立即清除以免遮蔽底座 numpy：
rm -rf /tmp/mc_pydeps/numpy*
```
执行业务脚本时，使用 `PYTHONPATH=/tmp/mc_pydeps:$PYTHONPATH python3 run.py`。

## 检查门
- 执行前与执行后分别打印基础 `python3` 的 `torch.__version__`、`torch_musa.__version__`、`numpy.__version__`，三者必须完全一致。
- 若使用本地隔离装入的 `onnxruntime_musa`，必须确认 `import onnxruntime as ort; ort.__file__` 指向 `/tmp/mc_iso_venv` 或 `/tmp/mc_pydeps`，且 `ort.__version__` 含 `+musa.`。
