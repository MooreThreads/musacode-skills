# 参考样例 示例交付报告：`Xenova/resnet-50`（ONNX Runtime MUSA 单卡推理与 CPU 对照）

> 历史示例使用了严格模式。是否禁用 CPU 回退、是否补原 PyTorch 对照，按用户任务选择。

- **模型 ID / 任务规范**：`Xenova/resnet-50`（自带 `onnx/model.onnx`，CV 图像分类）
- **执行引擎与设备**：ONNX Runtime MUSA `1.23.0+musa.26d77422`（公网 `OrtMusaV0.27.7` S5000 wheel 隔离安装） | `MUSAExecutionProvider` (`device_id=0`)
- **来源与镜像路径**：
  - `onnxruntime-musa`：公网公开 S5000 wheel + `SHA256SUMS` 校验，经 `pip install --no-deps --target` + 清华 PyPI 补齐轻量纯 Python 依赖（随后删除 `<target>/numpy*` 保护基础 `numpy 1.26.1`）。
  - 模型权重与样例图：`HF_ENDPOINT=https://hf-mirror.com` + `HF_HUB_DISABLE_XET=1` + HTTPS `curl`。
- **两级四重防 CPU 静默回退与数值精度结论**：
  1. **隔离安装来源核验**：`onnxruntime.__version__ == "1.23.0+musa.26d77422"`，路径位于独立 `--target` 目录，基础 `torch` / `torch_musa` / `numpy` 零改动。
  2. **Provider 首位核验**：`sess.get_providers[0] == "MUSAExecutionProvider"`。
  3. **禁用静默回退核验**：`so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")` 直接建会话成功（零 CPU 回退节点），Profiling 记录到真实 `MUSAExecutionProvider` Conv/MaxPool/Add/Relu Kernel 事件。
  4. **真实显存与输出有效性**：存活期 `mthreads-gmi` 实测占显存 `1356 MiB`，退出后归 `0 MiB`；与 ORT-CPU 同 `.npy` 输入对照 `cosine = 0.9999930`，`max_abs_diff = 0.13813`，`0` 个 `NaN/Inf`。Top-5 命中猫类：`tabby, tabby cat` (`0.68938`)、`Egyptian cat` (`0.14077`)、`tiger cat` (`0.04137`)。
- **耗时统计**：Warmup `12.85s` | Steady-State `p50 = 7.494ms`、`p95 = 13.196ms`。

---

## 附录：PyTorch 现场导出类模型（`google-bert/bert-base-chinese`）实测摘要

针对无现成 `.onnx` 的导出类模型（如 `google-bert/bert-base-chinese`）：
- **导出策略**：`attn_implementation="eager"` + `torch.onnx.export(..., opset_version=17, dynamo=False, dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, ...})` 过 `onnx.checker`（`406,913,499 B`）。
- **两级 Profiling 防回退审计**：动态轴 Transformer 中少数辅助形状计算（`Cast/Concat/Equal/Expand/Gather/Reshape/Unsqueeze/Where`）触发严格模式拒收时，启用 ORT Profiling 审计确认：`MUSA` 侧 `3,608` 节点（含全部 `MatMul`/Attention 核心算力），`musa_dur_ratio = 0.9961`（99.61% 耗时在 MUSA），`0` 个核心算力算子落在 CPU；存活期 `mthreads-gmi` 实测 `1225 MiB` -> 结束回 `0 MiB`。
- **双对照精度指标**：`ONNX(CPU) vs PyTorch` `cosine = 0.999999999999242` (`max_abs = 1.53e-5`)；`ORT-MUSA vs ORT-CPU` `cosine = 0.9999932` (`max_abs = 0.0802`)，`0` 个 `NaN/Inf`；中文同义句相似度 `0.91218` vs 无关句 `0.71477`（`margin = +0.19741`）。Warmup `7.85s`，Steady `p50 = 20.341ms`。

---

## 可选复现参考（自有 S5000）

### 第 1 段 · 环境检查与隔离安装 ORT-MUSA（`OrtMusaV0.27.7`）

```bash
mthreads-gmi
mkdir -p /tmp/mc_ort_wheel /tmp/mc_ort_target
curl -fsSL --retry 3 -o /tmp/mc_ort_wheel/onnxruntime_musa-1.23.0+musa.26d77422-cp310-cp310-linux_x86_64.whl \
  "https://mt-vaas-web.tos-cn-beijing.volces.com/release/ort_musa/OrtMusaV0.27.7/S5000/onnxruntime_musa-1.23.0+musa.26d77422-cp310-cp310-linux_x86_64.whl"
printf "eb9c51a59b0808b31eaf64635352421fc1526e202ddad9c5e20b34e68914e0d6  /tmp/mc_ort_wheel/onnxruntime_musa-1.23.0+musa.26d77422-cp310-cp310-linux_x86_64.whl\n" | sha256sum -c -
pip install --no-deps --target /tmp/mc_ort_target /tmp/mc_ort_wheel/onnxruntime_musa-*.whl
pip install --target /tmp/mc_ort_target -i https://pypi.tuna.tsinghua.edu.cn/simple onnx coloredlogs flatbuffers protobuf sympy packaging
rm -rf /tmp/mc_ort_target/numpy*
export PYTHONPATH="/tmp/mc_ort_target:${PYTHONPATH:-}"
```

### 第 2 段 · 镜像优先获取公开 ONNX 模型与样张

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
```

### 第 3 段 · 单命令拉起、防静默回退校验与双对照

```bash
python3 musa-ort-bringup`（`demo/ort_image_classify.py`） --model Xenova/resnet-50
rm -rf /tmp/mc_ort_wheel /tmp/mc_ort_target
mthreads-gmi | head -20
```
