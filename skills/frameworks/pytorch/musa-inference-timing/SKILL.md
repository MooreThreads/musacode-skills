---
name: musa-inference-timing
description: |
  Measure single-card MUSA forward latency accurately with warmup iterations and torch.musa.synchronize().
  模型输出已验证，需要粗测单卡前向耗时时，使用预热和设备同步记录延迟。
  Triggers: "MUSA inference timing", "torch.musa.synchronize", "粗测单卡推理延迟", "MUSA 推理测速"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 粗测单卡推理延迟

## 执行步骤

1. 把 `model` 与输入张量 `x` 预先放在同一张 MUSA 卡，固定 batch、形状和 dtype。下面测量单次前向墙钟延迟，模型加载、输入搬运与后处理在计时范围之外。

   ```python
   from statistics import median
   from time import perf_counter

   import torch
   import torch_musa

   def forward_latency_ms(model, x):
       model.eval()
       samples = []
       with torch.inference_mode():
           for _ in range(10):
               model(x)
           for _ in range(30):
               torch.musa.synchronize(x.device)
               start = perf_counter()
               model(x)
               torch.musa.synchronize(x.device)
               samples.append((perf_counter() - start) * 1000)
       return median(samples), min(samples), max(samples)
   ```

2. 调用 `forward_latency_ms(model, x)`。记录样本数、中位数、范围和测试条件，单位用毫秒。

## 预期与排查

- 比较改动时复用设备、输入与计时边界。波动与差异同量级时，写明本次粗测未分辨出差异。
- 测端到端请求时，将需要计入的预处理、传输、前向和后处理放进计时范围，等输出可用再停止计时。

## 参考资料

- [PyTorch Benchmark 指南](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [MUSA 设备同步 API 实现](https://github.com/MooreThreads/torch_musa/blob/main/torch_musa/core/device.py)
