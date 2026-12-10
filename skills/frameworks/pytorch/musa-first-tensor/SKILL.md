---
name: musa-first-tensor
description: |
  Verify torch_musa works end-to-end by creating a small tensor on musa:0 and running a basic computation.
  用一个小张量验证 torch_musa 能在 MUSA GPU 上创建张量、执行计算并返回预期结果。
  Triggers: "first MUSA tensor", "torch_musa smoke test", "运行第一个 MUSA 张量", "验证 torch_musa"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 运行第一个 MUSA 张量

## 执行步骤

在已配套安装 PyTorch 与 `torch_musa` 的 Python 环境执行。

   ```python
   import torch
   import torch_musa

   assert torch.musa.is_available(), "MUSA device unavailable"
   device = torch.device("musa:0")
   x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
   y = x * 2 + 1
   assert y.device == device
   torch.testing.assert_close(y.cpu(), torch.tensor([3.0, 5.0, 7.0], dtype=torch.float32))
   print(y.device, y.cpu().tolist())
   ```

## 预期与排查

- 预期打印 `musa:0 [3.0, 5.0, 7.0]`。若计算失败，记录最先出错的语句和原始异常，再用此小例子复查。

## 参考资料

- [torch_musa 用法](https://github.com/MooreThreads/torch_musa#usage)
- [PyTorch 张量比较](https://docs.pytorch.org/docs/stable/testing.html)
