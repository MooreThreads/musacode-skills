---
name: musa-torch-tuning
description: |
  Systematically tune torch_musa inference parameters (dtype/BF16/FP16, SDPA vs eager, torch.compile, MUSA Graph, DataLoader/pin_memory, and short-batch cold-start latency) with controlled A/B verification.
  在已跑通的 torch_musa 推理上单变量验证 dtype、SDPA、torch.compile、MUSA Graph、供数参数与短批冷端到端调优。
  Triggers: "torch_musa tuning", "PyTorch MUSA optimization", "torch.compile MUSA", "MUSA Graph", "torch_musa 调优", "PyTorch 推理加速"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# Torch 单变量调参

## 推理模式与梯度

依据 Torch 推理调优交接（2026-11-29）与 [PyTorch inference mode 文档](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)。`model.eval` 固定 dropout、BatchNorm 等层的推理行为。`with torch.inference_mode:` 覆盖预热、forward 和精度窗口中的 `.cpu.numpy`，避免保留 autograd 图。遇到 `Can't call numpy on Tensor that requires grad` 时，检查输出的生成位置和执行线程，在该上下文重新生成输出。

## 参数与运行证据

| 候选 | 实际生效证据 | 决策 |
|---|---|---|
| FP32/BF16/FP16 | 参数、输入及模块实际 dtype 可用于定位 autocast 生效域 | FP16 可能溢出，BF16 有量化误差。敏感层可保留基线 dtype。对用户已有模型，量化或改变模型需单独授权 |
| SDPA / eager | A/B 对照时保持相同输入，比较 eager 与 SDPA 的输出误差和延迟，核对退出后显存归零，交付实测参数命令与报告 | 后端可能仍选 math。形状、mask、causal、scale 和 dtype 可用于定位误差，trace 或运行时日志可查实际 backend |
| `torch.compile` / MUSA Graph | 编译日志、graph break、重编译、capture/replay 与输入变化可解释结果 | 固定形状可简化排查。JIT 与编译缓存影响首轮，关注冷启时可单测。图依赖当前后端支持 |
| batch / pin_memory / DataLoader | 实际批次、pinned 标志、worker 供数和拷贝时间线可定位差异 | 可从小批试起，按目标测 Host 或设备驻留路径。pin/non_blocking 依赖运行时支持，可查工作区 `musa-environment-check`。异步拷贝完成后才能重用输入缓冲 |

- 依据同一调优交接。稳态计时窗在加载和初始化之后。怀疑配置间状态串扰时，可隔离输入缓冲、预热、编译和图缓存，或用原权重重建实例。原精确路径可作参考，CPU 对照可查工作区 `musa-cpu-parity`。
- MUSA Graph 固定输入地址并在每轮刷新。怀疑陈旧输出时，可用不同输入 A→B→A 核查。变长输入见 `静态长度桶`。
- 图内融合受布局和库边界限制。自定义算子的 fake 实现需与实际 dtype、shape 和 stride 一致才适合用于完整编译图。

## 短批冷端到端

依据 2026-11-29 调优补充与 Transformers 的 [模型加载](https://huggingface.co/docs/transformers/v4.47.1/en/main_classes/model) 和 [动态填充](https://huggingface.co/docs/transformers/main/en/pad_truncation) 文档。

- 支持时可在 `from_pretrained(..., torch_dtype=target_dtype, low_cpu_mem_usage=True)` 指定目标 dtype，避免先构建完整 FP32 模型再降精度。部分版本参数名为 `dtype`，加载选项也因版本而异。需要定位加载开销时，可查实际 dtype、峰值 CPU RSS 或加载耗时。
- 允许调序的离线短批可按 token 长度分组，用 `padding=True` 填充到各批最长序列。保留样本 ID 可按原顺序还原输出。端到端时间包含实际排序和分批开销。
- 冷端到端从新进程启动计到首批结果可用，涵盖加载、分词/分批、设备搬运、首次 forward、同步和读回。关注冷启动时可注明缓存状态与编译成本。用户同时关注稳态时，可在预热后另测 samples/s 或 tok/s。
