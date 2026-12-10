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

[未验证] 参考 [PyTorch inference mode 文档](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)。每臂先调用 `model.eval()`，将预热、计时 forward 和独立精度窗口里的 `.cpu().numpy()` 置于 `with torch.inference_mode():` 内，重新在该上下文生成输出。前者固定 dropout、BatchNorm 等层的推理行为，后者避免保留 autograd 图。遇到 `Can't call numpy() on Tensor that requires grad` 时，先检查输出的生成位置和执行线程。

[未验证] 配合 `musa-perf-tuning`（ABBA） 测量契约。用同一份参数化脚本跑基线、候选扫参、同源精度检查和 A1→B1→B2→A2。将加载和初始化放在稳态计时窗外，冻结设备、权重和输入，候选间可复用只读权重。各臂独立准备输入缓冲、预热、编译/图状态和会影响结果的缓存。候选会修改权重、模块状态或全局后端时，用原权重重建独立实例或进程。精度用 `musa-cpu-parity`（CPU 对照） 或原精确路径。

| 候选 | 实际生效证据 | 决策 |
|---|---|---|
| FP32/BF16/FP16 | 打印参数、输入及关键模块实际 dtype，核实 autocast 生效域 | 防 FP16 溢出和 BF16 量化误差。敏感层保留基线 dtype；量化或改变模型需单独授权与质量验证 |
| SDPA / eager | 核实形状、mask、causal、scale 一致，trace 或运行时日志查 backend | eager 先提供正确性对照。比较同 dtype；覆盖非典型长度、padding 和实际 head dim。后端可能仍选 math |
| `torch.compile` / MUSA Graph | 查编译日志、graph break、重编译、capture/replay 与输入变化 | 从固定形状起步。首轮 JIT、编译缓存和稳态分列，热轮要证明实际运行编译路径。按照当前后端支持再使用图 |
| batch / pin_memory / DataLoader | 同任务样本数、实际批次、pinned 标志、worker 供数队列和拷贝时间线 | 先扫小批，区分数据驻留与 Host 路径。仅在 `musa-environment-check`（共享环境能力） 和运行时实际支持时启用 pin/non_blocking。保持输入缓冲生命周期，异步拷贝完成后才重用 |

编译时间单列并设上限。同一配置跑不同输入的 A→B→A 对照，图需固定地址且每次刷新输入，检查新输出与对应 eager 输出一致。候选失败优先减回单变量；固定形状特化仅在业务输入契约允许时采用。若编译后图内融合仍被布局/库边界阻断，先定位一个会在全图收益的连续区域。使用自定义算子时验证 fake 实现的 dtype、形状和 stride 声明与真实现匹配，再回完整编译图验收净收益。

## 短批冷端到端

[未验证] 参考 Transformers 的 [模型加载](https://huggingface.co/docs/transformers/v4.47.1/en/main_classes/model) 和 [动态填充](https://huggingface.co/docs/transformers/main/en/pad_truncation) 文档。

1. 支持时在 `from_pretrained(..., torch_dtype=target_dtype, low_cpu_mem_usage=True)` 直接指定目标 dtype。按已装版本核对参数名（部分版本用 `dtype`）及加载选项的支持情况。目标是避免先构建完整的 FP32 模型再降精度。记录实际 dtype、峰值 CPU RSS 和加载耗时，按原精度线核对输出。
2. 在允许调序的离线短批中，按实际 token 长度排序，将相近长度放入同一小批，用 `padding=True` 仅填充到当前小批最长序列。保留原样本 ID，按原顺序交付输出。固定截断规则与有效 token 数，计入排序和分批的开销。
3. 冷端到端从一次新进程启动计到首批有效结果可用，包含必要的加载、分词/分批、设备搬运、首次 forward、同步和读回。记录文件缓存状态及编译成本。另测固定预热后的稳态吞吐，分别报告冷端到端耗时和稳态 samples/s 或 tok/s，并按各自目标选择参数。
