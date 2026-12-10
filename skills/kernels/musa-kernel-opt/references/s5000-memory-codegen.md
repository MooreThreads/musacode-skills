# S5000 访存与编译取证

对照时可参考[测量口径](measurement.md)。逻辑字节、目标层流量和事件窗口各有含义，性能比较取决于 shape、dtype、stride、视图起点与编译参数。

| 现象 | 可选对照 | 诊断线索 |
|---|---|---|
| stride 增大后变慢 | 固定元素数和运算，换 lane 到地址的映射 | 同一 warp 相邻 lane 地址、实际事务，区分访存合并与每线程打包 |
| 源码用了 `float4` 但性能不动 | 标量 vs 16 B 向量路径，分别测对齐和偏移视图 | 双指针、行起点和 stride 对齐，整组边界、标量尾部、实际指令和路径标记 |
| load 之间疑似串行 | 同一安全地址域，改变独立 load 的发出与消费顺序 | 同符号汇编中的 load、首次消费、条件分支和等待。越界保护内的 load 只在安全分支执行 |
| 加 shared memory（LDS）后变慢 | 固定工作量，对比无 staging、有 staging、改变 shared stride/padding | bank 冲突字段（如可用）、每 block shared bytes、同步与驻留。算入 padding 加大的 shared bytes |
| 归约结果偶发漂移 | 比较标量参考、块内树和经验证的 shuffle 版本 | 同逻辑分组、同 dtype、尾部零填充、同步参与集合和读写范围。每 warp 出一个 partial，块内跨 warp 读 partial 前用统一参与的屏障 |
| 只改 flag，耗时明显变化 | 同一个 TU、符号和输入分别构建，收集资源元数据和指令 | FMA/contraction、转换舍入、寄存器、spill/private memory、shared memory 与网格。精度阈值同样绑定原契约 |

16 B 向量路径依赖实际输入和输出地址对齐。逐行访问时，对齐适用于每个行起点。整组不得访问逻辑尾部之外，余数可走有界标量路径。守卫缺失也可能数值全绿；可选用只偏移输入、只偏移输出或非整除的用例检查设备路由和结果。

warp→block 归约的 shuffle 参与者取决于目标宽度、intrinsic、mask、逻辑组和尾部。partial warp 可用完整线程组、越界 lane 填单位元和统一参与的块内 shared-memory 屏障实现。更窄的内存次序只适用对应作用域，跨 block、跨流的 global 发布另有可见性与前进性条件。

## 从 IR 到实际指令

LLVM IR 与设备汇编须使用同一 TU 的实际架构、优化、宏和 include。下面是`已验证样例`的参数，输出到作业目录的 `build/`。

```sh
mcc -O3 -std=c++17 --offload-arch=mp_31 --cuda-device-only -S -emit-llvm \
  musa-kernel-microbench`（`demo/clip-vector.mu`） -o build/clip-vector.ll
mcc -O3 -std=c++17 --offload-arch=mp_31 --cuda-device-only -S \
  musa-kernel-microbench`（`demo/clip-vector.mu`） -o build/clip-vector.s
grep -nE 'define.*clip_(vector|scalar)|load |store ' build/clip-vector.ll
grep -nE 'clip_(vector|scalar)|LSU\.(LD|ST)\.B(32|128)|temp_reg_count|private_memory_size' \
  build/clip-vector.s
```

IR 没有显式 `<4 x float>` 时，后端仍可能合成宽指令。最终汇编的宽度和资源元数据可核验主体与尾部，设备路由与净计时可确认实际命中与收益。仅有 IR 时，可从关联符号、内建、地址空间与分支诊断，并如实标注缺失的机器指令证据。

## FP16/BF16 迁移与构建

- PyTorch 扩展的 `at::opmath_type` 定义在 `<ATen/OpMathType.h>`。报 `no template named 'opmath_type' in namespace 'at'` 可查此头。FP16/BF16 的 SiLU、GELU、Exp、Tanh 和多步乘加可用 FP32 中间运算、末尾转回输出 dtype。 `__half2` 可用于成对加载和存储，拆成 FP32 通道计算可避免反复低精度截断。
- 半精度转换和打包接口的声明、参数及舍入语义取决于目标 SDK。可用下例查默认头，SDK 在其他位置时替换 include 路径。

  ```sh
  grep -nE '(__half22float2|__float22half2|__halves2half2)[[:space:]]*\(' \
    "${MUSA_HOME:-/usr/local/musa}/include/musa_fp16.h"
  ```

- `MUSAExtension` 中同目录的 `.cpp` 与 `.mu` 使用不同主名，例如 `binding.cpp` 和 `kernel.mu`，避免 Ninja 报 `multiple rules generate <stem>.o`。扩展的 `TORCH_MUSA_ARCH_LIST` 给数字，例如 `"31"`。直接调用编译器时用 `mcc --offload-arch=mp_31`。
- 出处为 2026-11-29 。此清单未在 目标环境复跑 FP16/BF16 扩展构建或精度测试。下文历史记录中的 `mp_31` 实测范围为直接调用 `mcc` 的 FP32 样例。

## 出处与验证

- 2026-11-29 MTT S5000，`mcc` 5.3.0、`mp_31`。仓内 `clip-vector.mu` 的标量函数发出 `LSU.LD.B32` / `LSU.ST.B32`，向量函数含 `B128` 主体与 `B32` 尾部。向量化基准样例 实测单边偏移选择标量，奇数尾部和输出守卫通过。
- 历史 KB 原子笔记《S5000 上未对齐向量读不会算错》（2026-09-18）。在记录中的一次 S5000/SDK 4.3.8 偏移对照中，去掉守卫后数值仍对，路径计数判红。仅适用于该记录的观察，守卫仍按 SDK 契约保留。
- 历史 KB 原子笔记《mp_31 上 mcc 按源码顺序发 load，条件分支会等全部在途访存》《S5000 块内只经 smem 的屏障用 __syncthreads_lm》（2026-09-29）。分别记录 S5000 的 load/等待位置对照，以及 `__syncthreads_lm` 用于块内仅 shared memory 交换的历史实测，接口和同步作用域以目标 SDK 为准。
- 表中 LDS bank、归约和 occupancy 决策是待核的诊断步骤。出处为[本仓架构卡](architecture.md)和 SOP `llama-cpp-kernel-experiment-workflow/core.md` §2.5.2、§4.4。当前 MTT S5000 样例未采集计数器，也未执行 LDS/warp 归约。
