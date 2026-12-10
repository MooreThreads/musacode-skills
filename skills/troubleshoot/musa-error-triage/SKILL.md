---
name: musa-error-triage
description: |
  Triage unknown MUSA runtime errors across device, dependency, and operator layers and produce a minimal reproducer.
  MUSA 报错缺少明确的显存或设备放置线索时，按设备、依赖和算子三层缩小范围并保留最小复现。
  Triggers: "MUSA error triage", "torch_musa error", "MUSA 报错排查", "定位首个 MUSA 报错"
metadata:
  version: "1.0.0"
  category: troubleshoot
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 定位首个 MUSA 报错

## 执行步骤

1. 保留最早的可复现异常和输入的形状、dtype。用运行程序的 Python 解释器记录 Python 及两个包的安装版本，再用 `mthreads-gmi -L` 记录设备型号。

   ```bash
   python3 --version
   python3 -m pip show torch torch_musa
   mthreads-gmi -L
   ```

2. 设备初始化失败时先检查设备可见性。导入或动态库加载失败时，核对解释器、配套版本及报错中的库名。只有特定操作失败时，在相同设备上用同形状、同 dtype 的合成输入复现。
3. 一次只改变一个条件，保留能复现的最短脚本和结果。GPU 运算异步执行时，可在最小例子中于疑似操作后调用 `torch.musa.synchronize()` 辅助定位。

## 预期与排查

- 将结果收敛到可复现的设备、依赖或算子异常。已有明确显存不足或设备放置线索时，可用对应的专项技能。
- 对外分享采集结果前，保留包版本和设备型号，删去主机路径、设备标识和业务数据。

## 参考资料

- [torch_musa 项目说明](https://github.com/MooreThreads/torch_musa)
- [MUSA 设备 API 实现](https://github.com/MooreThreads/torch_musa/blob/main/torch_musa/core/device.py)
- [MTGMI 查询说明](https://docs.mthreads.com/gmc/gmc-doc-online/gmi/faq/)
