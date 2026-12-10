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

# 技能 9：ONNX Runtime MUSA 五步开箱

> 适用场景：运行自带 `.onnx` 的公开模型，或从 PyTorch 模型现场导出 ONNX 后在 MUSA 卡上跑通、防回退并完成精度对比与测速。公开参考见 [knowledge/ort-musa-official-ref.md](references/ort-musa-official-ref.md)。

## 五步标准化流水线

### ① 探测与隔离安装（严禁污染基础 `torch`/`torch_musa`）
1. 探测 Python 解释器（当前公开 S5000 Wheel 匹配 `x86_64` + `cp310` + MUSA SDK `4.3.8`）；若已处于摩尔线程官方 ONNXRuntime-MUSA 容器且 `ort.__version__` 含 `+musa.`，可直接复用。
2. 否则先试新建隔离 `venv --system-site-packages`；若受限容器 `python3 -m venv` 静默失败（`rc=1`）或缺失 `ensurepip`，立即切 **`pip install --target /tmp/mc_ort_pydeps`**：
   - 用 `curl -fsSL --retry 3` 下载并校验公开 S5000 `OrtMusaV0.27.7` Wheel 及 `SHA256SUMS`（防偶发 SSL 超时）；
   - `pip install --no-cache-dir --no-deps ...whl`（不升级基础 `numpy`），再优先走清华 PyPI 镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 加 `"numpy<2"` 补全缺失纯 Python 依赖（`protobuf`、`flatbuffers`、`packaging`、`sympy`、`coloredlogs`、`onnx`）；
   - **防 `numpy` 遮蔽**：即使带 `"numpy<2"`，`pip --target` 仍可能顺带拉出 `numpy-1.26.x` 覆盖底座，安装后务必检查并删除 `/tmp/mc_ort_pydeps/numpy*`。
3. 检查 `ldd libonnxruntime_providers_musa.so` 确认零 `not found`；核对基础 `torch` / `torch_musa` / `numpy` 版本丝毫未变。

### ② 已有 ONNX 拉取或 PyTorch 现场导出（含 Mirror-First）
- 先按 `技能 2`（`HF_ENDPOINT=https://hf-mirror.com` → ModelScope）获取目标仓库；
- **已有 `.onnx` 仓库**：直接定位目标 `.onnx`（及可能存在的外部 `.onnx_data` 权重同目录）；
- **无 `.onnx` 的 PyTorch 仓库**：Transformer 类模型优先带 `attn_implementation="eager"` 加载以减少 `sdpa` 动态索引图；用 `torch.onnx.export(..., opset_version=17, do_constant_folding=True, dynamo=False)`（兼容动态输入轴 `dynamic_axes` 或官方推荐静态输入维度）导出，随后运行 `onnx.checker.check_model` 验证结构完整（先不要盲目开 `onnxslim`，防止破坏动态轴与检测头拓扑）。

### ③ MUSA EP 上卡与两级防 CPU 静默回退闸（缺一判失败）
创建会话时仅提供 `providers=[("MUSAExecutionProvider", {"device_id": 0})]` 并开启 `enable_profiling=True`：
1. **一级严格模式（先试 `session.disable_cpu_ep_fallback=1`）**：纯视觉等算子全支持图应直接通过；
2. **二级 Profiling 逐节点审计模式（仅当动态shape Transformer 导出因宿主 Shape/Gather/Mask 索引节点被严格模式拒收时触发）**：去掉 `disable_cpu_ep_fallback=1` 启动后解析 Profiling JSON（`cat=="Node"`），必须确认 **核心计算算子（`MatMul`/`Gemm`/`FusedMatMul`/`Conv`/`LayerNormalization`）零一落 CPU，主要算力占比（`dur`）与算子数运行在 `MUSAExecutionProvider`**；
3. **身份与 Provider 首选门**：`ort.__version__` 含 `+musa.`、`ort.__file__` 位于隔离目录或官方容器、`sess.get_providers()[0] == "MUSAExecutionProvider"`（注：ORT 1.23+ 会在 `[1]` 自动附带 `CPUExecutionProvider`）；
4. **真显存闭环门**：会话存活期 `mthreads-gmi` 可见非零显存，结束后归零。

### ④ 同源 `.npy` 输入三端双对照（严禁各随各的随机数）
- 先用 NumPy 固定种子生成或预处理好输入存为 `.npy`，PyTorch 侧通过 `torch.from_numpy` 读取，确保 **PyTorch / ORT-CPU / ORT-MUSA 三端逐字节共享同一份输入**：
  - 导出类任务：**Exported-ONNX(ORT-CPU) vs 原 PyTorch** AND **ORT-MUSA vs ORT-CPU** 双双通过；
  - 已有 ONNX 任务：**ORT-MUSA vs ORT-CPU** 通过；
- **分任务容差基准**：FP32 连续输出 `cos >= 0.999`、`0 NaN/Inf`；半精度可按官方容差适当放宽，若 TTS 声码器出现相位偏移尝试关 `allow_tf32=0` 或转回 FP32；目标检测比集合级框 `IoU >= 0.90`；ASR/分类核验核心语义/WER。

### ⑤ Demo 验证与三段式基准输出（单脚本合步 & 达标即停）
- 尽量将「导出（如需） + 严格/Profiling 双级上卡审计 + 同源 `.npy` 双对照 + Warmup/P50/P95 计时 + Demo 输出 + 显存采样」合并在**同一个脚本**中一次跑完；
- 上述门禁一次通过且进程退出显存回 `0 MiB` 后**立即交付收尾**，禁止追加额外对照轮次或反复微调参数；遇到 TTS 声码器相位偏移超过 3 轮仍未收敛时立即止损回报。
- 输出实际推理结果（分类标签、句向量余量、音频/检测框等）、**Warmup / Steady-State / P50&P95 三段耗时**、显存占用与三段式复现脚本（`<= 512 KB`）。
