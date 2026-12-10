---
name: musa-cpu-parity
description: |
  Compare numerical outputs between MUSA GPU and CPU reference using identical weights and inputs.
  模型在 MUSA 跑通后，用同一份权重和输入与 CPU 参考对照，检查数值误差是否满足任务要求。
  Triggers: "MUSA CPU parity", "numerical accuracy check", "对照 CPU 与 MUSA 精度", "MUSA 精度对齐"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 对照 CPU 与 MUSA 精度

## 执行步骤

1. 使用同一份权重和同一份预处理后的输入。以下模板用一个小模型示范，实际对照时替换成自己的模型和输入。模型返回多个字段时，两端取同一个输出张量。

   ```python
   from copy import deepcopy
   import torch
   import torch_musa

   device = torch.device("musa:0")
   cpu_model = torch.nn.Linear(3, 2).eval()
   musa_model = deepcopy(cpu_model).to(device).eval()
   x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
   with torch.inference_mode():
       expected = cpu_model(x)
       actual = musa_model(x.to(device)).cpu()
   assert actual.shape == expected.shape
   assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
   print("max_abs_error", (actual - expected).abs().max().item())
   torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
   ```

## 预期与排查

- `rtol` 和 `atol` 分别是相对和绝对容差。这里的 `1e-3` 仅用于入门例子，实际验收按任务要求或参考实现设定，并根据需要收紧。
- 对照失败时，先核对两端的输入、权重、预处理和 dtype，再定位第一个出现差异的输出。记录误差、容差和触发样例。

## 参考资料

- [PyTorch 张量比较](https://docs.pytorch.org/docs/stable/testing.html)
