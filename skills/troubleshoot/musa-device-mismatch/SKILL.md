---
name: musa-device-mismatch
description: |
  Diagnose and fix device mismatch errors across model parameters, buffers, and input tensors on MUSA GPUs.
  迁移到 MUSA 后遇到报错或结果异常时，核对模型参数、缓冲区和输入张量的设备是否一致。
  Triggers: "MUSA device mismatch", "tensor device error", "排查设备不一致", "CPU MUSA 设备混用"
metadata:
  version: "1.0.0"
  category: troubleshoot
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 排查设备不一致

## 执行步骤

1. 迁移后主动核对设备。在前向调用前运行下面的片段，其中 `model` 是当前模型，`x` 是输入张量示例。字典或列表中有多个张量时，逐个检查。

   ```python
   from itertools import chain

   for name, tensor in chain(model.named_parameters(), model.named_buffers()):
       print(name, tensor.device)
   print("input", x.device, x.shape, x.dtype)
   ```

2. 在单卡推理中，使用 `model.to(device)` 和 `x = x.to(device)` 统一设备。创建临时张量时，可用 `torch.zeros_like(x)` 或 `device=x.device`。索引张量保留原有整数 dtype。

## 预期与排查

- 用同一输入重跑，核对相关张量位于目标设备，并对照输出。多卡环境同时核对设备编号。

## 参考资料

- [PyTorch Tensor.to](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html)
