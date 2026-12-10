---
name: musa-gpu-inspect
description: |
  Inspect Moore Threads MUSA GPU inventory, VRAM usage, and utilization using mthreads-gmi.
  查看 MUSA GPU 清单、显存占用或利用率时，使用 mthreads-gmi 读取设备状态。
  Triggers: "mthreads-gmi", "MUSA GPU status", "VRAM usage", "查看 GPU 状态", "查看 MUSA 显存"
metadata:
  version: "1.0.0"
  category: environment
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 查看 GPU 状态

## 执行步骤

1. 用 `mthreads-gmi -L` 查看设备清单，再用 `mthreads-gmi` 查看状态概览。
2. 按当前工具显示的 GPU 编号查询详情，例如 `mthreads-gmi --query -i 0`。关注型号、显存已用与总量、GPU 利用率。容器里选卡时，以框架实际枚举到的设备编号为准。

## 预期与排查

- 怀疑负载变化时，在任务开始前和运行中各查一次。利用率反映采样窗口内的状况，短任务可能在两次采样之间执行完毕。
- 字段为 `N/A` 时，查当前工具和环境的支持范围。

## 参考资料

- [MTGMI 查询说明](https://docs.mthreads.com/gmc/gmc-doc-online/gmi/faq/)
