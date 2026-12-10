---
name: musa-ort-bringup
description: |
  Bring up ONNX models on ONNX Runtime MUSA (MUSAExecutionProvider) with CPU fallback disabled, profiling verification, numerical parity against ORT-CPU/PyTorch, and latency benchmarking.
  在 ONNX Runtime MUSA (MUSAExecutionProvider) 上完成五步模型开箱：导出或加载 ONNX、关闭 CPU 回退、算子上卡核验、双对照精度验证与测速。
  Triggers: "ONNX Runtime MUSA", "MUSAExecutionProvider", "ORT MUSA bringup", "ONNX 模型上卡", "ORT-MUSA 开箱"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: onnxruntime
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# ONNX Runtime MUSA 单卡拉起

用 MUSA EP 跑通 ONNX 模型，确认核心算子实际在 MUSA 上执行，用同源输入与 ORT-CPU 对拍精度，并交付耗时、显存与复现脚本。运行路径和对照验收以用户任务为准。

## 环境和模型选项

- 公网 S5000 `OrtMusaV0.27.7` wheel 对应 `x86_64`、`cp310`、MUSA SDK `4.3.8`。摩尔线程官方容器中 `ort.__version__` 含 `+musa.` 且环境兼容时可直接复用。下载地址、可用于核验 wheel 的 `SHA256SUMS` 与容器见 [官方索引](references/ort-musa-official-ref.md)，SSL 偶发超时可用 `curl -fsSL --retry 3`。
- 严禁污染基础 `torch`/`torch_musa`。需要安装时可用 `venv --system-site-packages`；受限容器 `python3 -m venv` 静默失败（`rc=1`）或缺 `ensurepip` 时可用 `pip install --target /tmp/mc_ort_pydeps`。wheel 可用 `pip install --no-cache-dir --no-deps ...whl`。若缺 `protobuf`、`flatbuffers`、`packaging`、`sympy`、`coloredlogs` 或 `onnx`，可在隔离环境加 `"numpy<2"` 补包，镜像参数为 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- 即使带 `"numpy<2"`，`--target` 也可能拉入 `numpy-1.26.x` 并遮蔽底座。遇 ABI 冲突可检查并移除本任务隔离目录里的 `numpy*`。EP 缺失时可用 `ldd libonnxruntime_providers_musa.so` 查 `not found`，用 `ort.__file__` 和 `ort.__version__` 查是否导错包。
- 已有 ONNX 资产可直接使用，外部 `.onnx_data` 权重按模型相对路径放置。缺模型时可用 `镜像预取`（`HF_ENDPOINT=https://hf-mirror.com`、ModelScope）。
- 需要导出时，Transformer 的 `attn_implementation="eager"` 可避开 `sdpa` 动态索引问题。导出参考 `torch.onnx.export(..., opset_version=17, do_constant_folding=True, dynamo=False)`。PyTorch 2.9 默认 `dynamo=True`，依赖 `onnxscript`。结构异常可用 `onnx.checker.check_model` 定位，`onnxslim` 可能影响动态轴或检测头拓扑。用 `onnx 1.23+` 的 `helper.make_model(...)` 手工建图时传 `ir_version=10`（或 `<=11`），默认生成的 `ir_version=14` 会被 ORT-MUSA `1.23` 拒载。

## 核心算子上卡与同源对照

- 建会话可用 `providers=[("MUSAExecutionProvider", {"device_id": 0})]`。ORT 1.23+ 会自动附带 `CPUExecutionProvider`。首位 provider 和显存变化可辅助排查，核心算子实际设备可用 `enable_profiling=True` 并读 Profiling JSON 的 `cat=="Node"` 事件核实，例如 `MatMul`、`Gemm`、`FusedMatMul`、`Conv`、`LayerNormalization`。
- 若用户要求零 CPU 回退，可用 `session.disable_cpu_ep_fallback=1`。动态 shape Transformer 的 Shape、Gather 或 Mask 等辅助节点可能让严格模式拒载。此时 profiling 可用来区分辅助节点与核心计算节点。CPU 回退测到的数不当 MUSA 的数上报。
- 用同一份预处理输入比较 ORT-MUSA 与 ORT-CPU。可选用 NumPy 固定种子、以 `.npy` 固化输入。若任务还要验证导出一致性，可用 `torch.from_numpy` 读取同一输入，再加原 PyTorch 与 ORT-CPU 对拍。
- 容差按任务约定。FP32 可参考 `cos >= 0.999` 和 `0 NaN/Inf`，半精度容差可按任务与官方规格调整，检测框可参考集合级 `IoU >= 0.90`，ASR 或分类可比较语义、WER 或标签。TTS 声码器遇相位偏移时可试 `allow_tf32=0` 或 FP32。
- 交付时报告实际推理结果、耗时和显存，给可复现脚本。需要区分冷启与稳态或分析延迟分布时，可单列 warmup、稳态、P50/P95。遇到阻塞时如实回报首个清晰阻塞。
