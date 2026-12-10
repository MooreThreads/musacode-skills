---
name: musa-kernel-microbench
description: |
  Run minimal Native MUSA C++ (.mu) or Triton microbenchmarks to verify target device execution, numerical accuracy, and clean GPU event timing windows.
  用最小 MUSA C++ (`.mu`) 或 Triton 微基准验证目标设备执行、数值精度与净设备事件耗时窗口。
  Triggers: "MUSA microbench", "Triton MUSA benchmark", "mcc benchmark", "MUSA 算子微基准", "Kernel 测速"
metadata:
  version: "1.0.0"
  category: kernels
  framework: musa-cpp
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 最小 kernel 工作台

1. 按`musa-environment-check`（环境探测）确认授权窗口、空载显存、设备身份和工具版本。把二进制和 JIT 缓存放在作业目录。优先复用已安装的 SDK 和 Triton MUSA 后端。
2. 直接按样例命令编译 MUSA C++、跑机械校验，或运行 Triton JIT。C++ 侧检查 launch 错误和同步状态。Triton 侧打印实际 `GPUTarget`，使用 `musa:0` 张量，检查输出设备，全程关闭解释器。
3. 先过 CPU oracle、边界和路由门。替换 kernel 时保留固定输入、独立参考、实际输出消费、路径标记。用空、短于向量宽度、非整除、多 block、偏移及实际业务形状。符号出现或数值通过只能证明各自对应的门。
4. 分配、H2D/D2H、JIT、CPU 校验都在事件区间外。先预热并同步，同一流记录首末事件，等末事件后按调用数归一。Native 样例以 AB/BA 交替取 5 对，Triton 样例取 5 组单路径读数。保留原样本和 p50。事件批次可能跨主机提交空隙，尤其是 Python 路径。另测同步墙钟，正式 A/B 按[测量口径](references/measurement.md)先定噪声门，尽量维持单变量。
5. 要采 profiler 时另开一轮，按`musa-kernel-analysis`（分析 Skill） K2 核本机工具支持、过滤、目标符号和采集退出码。回到净运行后再比时间。进程退出后清理本次作业产物并核同卡显存。

设备不可用时，可在新进程、import 前设置 `TRITON_INTERPRET=1` 跑专门的 CPU 解释器夹具。保留单独的 CPU 结果。仓内本卡脚本的入口是设备模式，它会拒绝解释器。

## 出处与验证

- [已实测] 2026-11-29 MTT S5000。`mcc` 5.3.0、`mp_31` 的 Native 样例通过 K5-04 六组机械校验。Triton 3.2.0、torch 2.9.0.post1、torch_musa 2.9.0.post1+0217ad8 在 `musa` 后端通过四组 CPU 对拍，事件样本可读。记录含 `0 MiB` 前后快照。
- [已实测] 历史 KB 原子笔记《Triton 解释器对拍要在新进程里开 TRITON_INTERPRET》（2026-10-06，Triton 3.2.0 CPU-only）；本轮 Stage 用的是设备路径。
- [未验证] 对任意替换 kernel 的精度和速度需逐案实跑，当前 Stage 未运行 profiler。模板方法来自 SOP `llama-cpp-kernel-experiment-workflow/core.md` §2.5.2、[Triton Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) 的 mask 和 launch 示例，以及 [torch_musa](https://github.com/MooreThreads/torch_musa) 的设备与事件用法。
