---
name: musa-pytorch-port
description: |
  Port an existing CPU or CUDA PyTorch inference script to a single MUSA GPU and verify forward execution.
  将已有 CPU 或 CUDA 上的 PyTorch 推理迁到 MUSA 单卡，用一条真实输入验证模型前向。
  Triggers: "port PyTorch to MUSA", "CUDA to torch_musa", "迁移 PyTorch 推理", "PyTorch 迁到 MUSA"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 迁移 PyTorch 推理

## 执行步骤

1. 保留一条能在原环境运行的输入及参考输出。准备配套的 PyTorch 和 `torch_musa`，在 CPU 上按原有流程构造模型、加载权重。
2. 将下列模板接到原脚本，使用已加载权重的 `model` 和一个预处理好的输入张量 `x`。若模型接收多个张量，将它们一并移动到目标设备。

   ```python
   import torch
   import torch_musa

   if not torch.musa.is_available():
       raise RuntimeError("MUSA device unavailable")
   device = torch.device("musa:0")
   model = model.to(device).eval()
   x = x.to(device)
   with torch.inference_mode():
       output = model(x)
   ```

## 预期与排查

- 对照输出张量的设备、形状和参考值。保留显式 `import torch_musa` 来加载扩展，并用 `torch.musa.is_available()` 检查目标设备。原脚本里的 `torch.cuda.is_available()` 检查的是 CUDA。
- 检查模型中写死的 `.cuda()` 或设备名。使用可信的 PyTorch 状态字典时，可通过 `torch.load(..., map_location="cpu", weights_only=True)` 加载。如用到 CUDA 专用扩展，确认所需依赖有 MUSA 版本。

## 参考资料

- [torch_musa 用法](https://github.com/MooreThreads/torch_musa#usage)
- [PyTorch 权重加载](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [PyTorch 推理模式](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
