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

在授权的空闲卡上按[样例命令](demo/README.md#最小正确性与微基准)编译 MUSA C++ 或运行 Triton JIT，二进制与 JIT 缓存可放在作业目录。C++ 的 launch 和同步都有各自的运行时错误。Triton 的实际 `GPUTarget`、`musa:0` 张量和输出设备可用于判别设备路径。仓内 Triton 脚本的设备入口拒绝解释器。

按当前任务选输入、参考与事件窗口。可选做法：替换 kernel 时可保留独立参考、输出消费和路由标记，按需补空、短于向量宽度、非整除、多 block、偏移及业务形状。符号出现与数值正确分别说明目标路径和对拍结果。

样例在同一流以首末事件计时，等末事件后按调用数归一，分配、复制、JIT 与校验在窗外。Native 样例以 AB/BA 交替取 5 对，Triton 样例取 5 组单路径读数。事件批次可能包含主机提交空隙，尤其在 Python 路径。要进一步采集 profiler、墙钟或噪声时，查`musa-kernel-analysis`和[测量口径](references/measurement.md)。进程退出后只清理本次作业的资源。

设备不可用时，可在新进程、import 前设置 `TRITON_INTERPRET=1` 跑专门的 CPU 解释器夹具。CPU 结果单独报告。

## 出处与验证

- 2026-11-29 MTT S5000。 `mcc` 5.3.0、`mp_31` 的 Native 样例通过 向量化基准样例 六组机械校验。Triton 3.2.0、torch 2.9.0.post1、torch_musa 2.9.0.post1+0217ad8 在 `musa` 后端通过四组 CPU 对拍，事件样本可读。记录含 `0 MiB` 前后快照。
- 历史 KB 原子笔记《Triton 解释器对拍要在新进程里开 TRITON_INTERPRET》（2026-10-06，Triton 3.2.0 CPU-only）。上面的 MTT S5000 结果用的是设备路径。
- 样例记录限于所测 kernel 与输入，当前 MTT S5000 未运行 profiler。方法出处为 SOP `llama-cpp-kernel-experiment-workflow/core.md` §2.5.2、[Triton Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) 和 [torch_musa](https://github.com/MooreThreads/torch_musa)。
