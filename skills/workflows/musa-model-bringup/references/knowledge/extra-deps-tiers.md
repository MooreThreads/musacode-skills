# 运行期依赖分层与无污染隔离规范

> 核心原则：**绝不修改基础环境已安装的核心二进制包**（`torch`、`torch_musa`、`numpy` 基础版本、`sglang`）。任何新引入包均通过隔离目录完成。

## 依赖分层认知（来自千模实践归纳）
- **Tier 0（~80% 模型零额外依赖）**：可复用基础 `torch` / `torch_musa` / `transformers`。
- **Tier 1（高频低冲突纯 Python 工具包）**：如 `timm`、`open-clip-torch`、`ftfy`、`sentencepiece`、`einops`、`onnx`、`protobuf`、`flatbuffers`、`coloredlogs`。
- **Tier 2（版本分叉或领域专项栈）**：需钉住特定旧/新版 `transformers`（如 `4.57.x` vs `5.x`）或语音/视觉三方栈（`librosa`、`soundfile`、`av` 等）。

## 隔离安装两条安全分支（按环境探测选路）

### 分支 A：`python3 -m venv` + `pip` 可用（用户标准 S5000 / 完整 venv 环境）
```sh
python3 -m venv --system-site-packages /tmp/mc_iso_venv
/tmp/mc_iso_venv/bin/pip install --no-cache-dir \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-deps <wheel_or_pkg>
# 补纯 Python 依赖时可加 "numpy<2" 避免拉入 NumPy 2.x：
/tmp/mc_iso_venv/bin/pip install --no-cache-dir \
  -i https://pypi.tuna.tsinghua.edu.cn/simple "numpy<2" <pure_py_deps>
```

### 分支 B：受限容器缺失 `ensurepip` 或 `python3 -m venv` 返回非零（实测常见）
```sh
mkdir -p /tmp/mc_pydeps
python3 -m pip install --no-cache-dir --no-deps --target /tmp/mc_pydeps <wheel_or_pkg>
python3 -m pip install --no-cache-dir --target /tmp/mc_pydeps \
  -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 20 --retries 2 "numpy<2" <pure_py_deps>
# 若 numpy-1.26.x 遮蔽底座，可取消下一行注释，仅清理本任务自建目录：
# rm -rf /tmp/mc_pydeps/numpy*
```
执行业务脚本时，使用 `PYTHONPATH=/tmp/mc_pydeps:$PYTHONPATH python3 run.py`。

## 可选诊断
- 怀疑基础包被改动时，可核对基础 `python3` 的 `torch.__version__`、`torch_musa.__version__`、`numpy.__version__`。
- ORT-MUSA 包身份和实际节点设备见 `musa-ort-bringup`。
