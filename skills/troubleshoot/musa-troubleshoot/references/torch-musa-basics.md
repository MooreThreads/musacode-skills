---
title: torch_musa 入门
summary: 了解 PyTorch 如何通过 import torch_musa 接入 MUSA，以及如何选择设备、移动模型与输入。
category: MUSA 101
order: 40
---

# torch_musa 入门

`torch_musa` 为 PyTorch 提供 MUSA GPU 支持。示例显式导入 `torch_musa` 来加载扩展。用 `torch.musa.is_available()` 检查 MUSA 设备，用 `musa:0` 选择当前进程可见的第一张卡。按所用版本的发布说明核对 PyTorch、Python 和 SDK 环境。

```python
import torch
import torch_musa

assert torch.musa.is_available(), "MUSA device unavailable"
device = torch.device("musa:0")
x = torch.tensor([1.0, 2.0], dtype=torch.float32).to(device)
y = x + 1
print(y.device, y.cpu().tolist())  # musa:0 [2.0, 3.0]
```

模型推理时，让输入张量和模型参数位于同一设备。用 `model.eval()` 切换模型行为，用 `torch.inference_mode()` 执行前向。先核对小输入的输出设备和结果，再扩大输入规模。

## 参考资料

- [torch_musa 用法](https://github.com/MooreThreads/torch_musa#usage)
- [torch_musa 发布说明](https://github.com/MooreThreads/torch_musa/releases)
- [PyTorch Tensor.to](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html)
- [PyTorch 推理模式](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
