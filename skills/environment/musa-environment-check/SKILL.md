---
name: musa-environment-check
description: |
  Check Moore Threads MUSA GPU driver visibility via mthreads-gmi and verify PyTorch torch_musa device availability.
  首次使用 MUSA 或切换 Python 环境时，检查驱动列卡与 torch_musa 设备可见性。
  Triggers: "MUSA environment check", "torch_musa available", "mthreads-gmi", "MUSA 环境自检", "检查 MUSA 驱动"
metadata:
  version: "1.0.0"
  category: environment
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# MUSA 环境自检

## 执行步骤

1. 在准备运行程序的环境执行 `mthreads-gmi -L`，记录能否列卡。
2. 用启动程序的同一个解释器运行下列命令，按环境选择 `python3` 或 `python`。

   ```bash
   python3 -c 'import torch, torch_musa; print("torch", torch.__version__); print("available", torch.musa.is_available()); print("device_count", torch.musa.device_count())'
   ```

## 预期与排查

- 预期看到 `available True`，且 `device_count` 至少为 1。接着运行小张量计算验证环境。
- 工具在容器内不可用时，先在宿主机列卡，再核对容器设备分配。导入失败时，核对解释器、配套包版本和报错中的运行库。

## 参考资料

- [MTGMI 查询说明](https://docs.mthreads.com/gmc/gmc-doc-online/gmi/faq/)
- [torch_musa 发布说明](https://github.com/MooreThreads/torch_musa/releases)
