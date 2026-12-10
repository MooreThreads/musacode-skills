---
name: musa-oom-first-aid
description: |
  Triage MUSA GPU out-of-memory (OOM) errors by isolating the failing phase and systematically reducing workload size.
  MUSA 推理遇到显存不足或 OutOfMemoryError 时，定位发生阶段并缩小输入规模。
  Triggers: "MUSA OOM", "OutOfMemoryError", "显存不足", "MUSA 显存溢出排查"
metadata:
  version: "1.0.0"
  category: troubleshoot
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 排查推理显存不足

## 执行步骤

1. 记录异常发生在加载权重、前向还是生成。用 `mthreads-gmi -L` 查询设备编号，再用 `mthreads-gmi --query -i 0` 查看指定卡的显存，把 `0` 换成目标设备编号。对比任务开始前和重跑时的已用显存。
2. 推理时用 `model.eval()` 和 `torch.inference_mode()`。如果前向或生成失败，先将 batch 降到 1，再按模型类型逐项缩短文本或生成长度，或使用模型允许的较低输入分辨率。

## 预期与排查

- 重跑并记录可重复成功的输入规模。若权重加载或最小输入仍失败，核对模型大小与可用显存，再考虑较小的模型或显存更大的设备。

## 参考资料

- [MTGMI 查询说明](https://docs.mthreads.com/gmc/gmc-doc-online/gmi/faq/)
- [PyTorch 推理模式](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
