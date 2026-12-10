---
source: s5000-memory-notes+kernel-experiment-workflow+clip-vector@2026-11-29
---

# S5000 访存与编译取证

先冻结 shape、dtype、stride、视图起点和编译参数，再在同一设备上挑一个可证伪的候选。根据[测量口径](measurement.md)分别记录逻辑字节、目标层流量和事件窗口。

| 现象 | 最小对照 | 检查证据 |
|---|---|---|
| stride 增大后变慢 | 固定元素数和运算，换 lane 到地址的映射 | 同一 warp 相邻 lane 地址、实际事务，区分访存合并与每线程打包 |
| 源码用了 `float4` 但性能不动 | 标量 vs 16 B 向量路径，分别测对齐和偏移视图 | 双指针、行起点和 stride 对齐，整组边界、标量尾部、实际指令和路径标记 |
| load 之间疑似串行 | 同一安全地址域，改变独立 load 的发出与消费顺序 | 同符号汇编中的 load、首次消费、条件分支和等待。越界保护内的 load 仍留在安全分支 |
| 加 shared memory（LDS）后变慢 | 固定工作量，对比无 staging、有 staging、改变 shared stride/padding | bank 冲突字段（如可用）、每 block shared bytes、同步与驻留。算入 padding 加大的 shared bytes |
| 归约结果偶发漂移 | 比较标量参考、块内树和经验证的 shuffle 版本 | 同逻辑分组、同 dtype、尾部零填充、同步参与集合和读写范围。每 warp 出一个 partial，块内跨 warp 读 partial 前用统一参与的屏障 |
| 只改 flag，耗时明显变化 | 同一个 TU、符号和输入分别构建，收集资源元数据和指令 | FMA/contraction、转换舍入、寄存器、spill/private memory、shared memory 与网格。精度阈值同样绑定原契约 |

向量路径对**实际输入与输出视图地址**都验对齐。逐行处理时证明每一行起点满足对齐，或逐行选路径。整组最多访问到逻辑尾部之前，余数走有界标量路径。用只偏移输入、只偏移输出和非整除三类用例，逐项核 CPU 参考与预期设备路由。对齐守卫缺失有可能仍然数值全绿。

S5000 上做 warp→block 归约时，先查目标 warp 宽度和 intrinsic 语义。参与 shuffle 的 lane 必须与 mask、逻辑组和尾部一致。不能证明 partial warp 的条件时，可让完整线程组对越界 lane 使用归约单位元，再用 shared-memory 树与统一参与的块内屏障。只传 shared memory 数据时才考虑更窄的内存次序。存在 global 发布、跨 block、跨流交接时，逐项验证其可见性和前进性。

## 从 IR 到实际指令

从构建日志取真实编译命令，以完全相同的架构、优化、宏和 include 导出同一 TU 的 IR 和汇编。下例是已验证样例的参数。先在授权作业目录下准备 `build/`。

```sh
mcc -O3 -std=c++17 --offload-arch=mp_31 --cuda-device-only -S -emit-llvm \
  samples/clip-vector.mu -o build/clip-vector.ll
mcc -O3 -std=c++17 --offload-arch=mp_31 --cuda-device-only -S \
  samples/clip-vector.mu -o build/clip-vector.s
grep -nE 'define.*clip_(vector|scalar)|load |store ' build/clip-vector.ll
grep -nE 'clip_(vector|scalar)|LSU\.(LD|ST)\.B(32|128)|temp_reg_count|private_memory_size' \
  build/clip-vector.s
```

按函数体核对主体和尾部。即使 IR 没有显式的 `<4 x float>`，后端也可能合成宽指令。用最终汇编的宽度和资源元数据确认 codegen，再用设备路由与无插桩计时回答实际命中和收益。若工具只导出 IR，记关联符号、内建调用、地址空间、分支及缺失的机器指令证据。

## FP16/BF16 迁移与构建

- PyTorch 扩展使用 `at::opmath_type` 时显式加 `#include <ATen/OpMathType.h>`。见到 `no template named 'opmath_type' in namespace 'at'` 时先核此头。FP16/BF16 kernel 将输入提升到 `float`，用 FP32 完成 SiLU、GELU、Exp、Tanh 及多步乘加，再将最终结果转回输出 dtype。`__half2` 可用于成对加载和存储，拆成 FP32 通道后再计算，避免低精度中间值反复截断。
- 一次查齐目标 SDK 半精度转换和打包接口，核对声明、参数与舍入语义。默认安装位置可用下例，SDK 在其他位置时用实际 include 路径。

  ```sh
  grep -nE '(__half22float2|__float22half2|__halves2half2)[[:space:]]*\(' \
    "${MUSA_HOME:-/usr/local/musa}/include/musa_fp16.h"
  ```

- `MUSAExtension` 中同目录的 `.cpp` 与 `.mu` 使用不同主名，例如 `binding.cpp` 和 `kernel.mu`，避免 Ninja 报 `multiple rules generate <stem>.o`。扩展的 `TORCH_MUSA_ARCH_LIST` 给数字，例如 `"31"`。直接调用编译器时用 `mcc --offload-arch=mp_31`。
- [未验证] 出处为 2026-11-29 Wave 2 算子优化任务约定。此清单未在 Stage 复跑 FP16/BF16 扩展构建或精度测试。下文历史记录中的 `mp_31` 实测范围为直接调用 `mcc` 的 FP32 样例。

## 出处与验证

- [已实测] 2026-11-29 MTT S5000，`mcc` 5.3.0、`mp_31`。仓内 `clip-vector.mu` 的标量函数发出 `LSU.LD.B32` / `LSU.ST.B32`，向量函数含 `B128` 主体与 `B32` 尾部。K5-04 实测单边偏移选择标量，奇数尾部和输出守卫通过。
- [已实测] 历史 KB 原子笔记《S5000 上未对齐向量读不会算错》（2026-09-18）。在记录中的一次 S5000/SDK 4.3.8 偏移对照中，去掉守卫后数值仍对，路径计数判红。仅适用于该记录的观察，守卫仍按 SDK 契约保留。
- [已实测] 历史 KB 原子笔记《mp_31 上 mcc 按源码顺序发 load，条件分支会等全部在途访存》《S5000 块内只经 smem 的屏障用 __syncthreads_lm》（2026-09-29）。分别记录 S5000 的 load/等待位置对照，以及 `__syncthreads_lm()` 用于块内仅 shared memory 交换的历史实测。重跑须先核 SDK 接口和同步作用域。
- [未验证] 表中 LDS bank、归约和 occupancy 决策是待核的诊断步骤。出处为[本仓架构卡](architecture.md)和 SOP `llama-cpp-kernel-experiment-workflow/core.md` §2.5.2、§4.4。当前 Stage 样例未采集计数器，也未执行 LDS/warp 归约。
