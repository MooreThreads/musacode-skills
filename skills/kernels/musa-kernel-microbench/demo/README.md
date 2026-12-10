# 单卡样例

所有输入由 fixture.hpp 生成，使用 FP32 确定性小数值和独立 CPU 判据。设备程序在目标环境运行，进程退出后用设备管理器核记同卡 `0 MiB`。基线源码与构建输出分别留在任务目录。以下从仓根执行。

## MUSA 样例

在已授权、只暴露一张空闲 S5000 的环境里，先核对工具和设备映射。S5000 的 `mp_31` 选项以本机编译器支持为准。

```sh
set -eu
mthreads-gmi
mcc --version
mkdir -p build
mcc -O3 -std=c++17 --offload-arch=mp_31 samples/op_probe.mu -lmusart -o build/op-probe
./build/op-probe copy 1 4097 10
mthreads-gmi
```

如 SDK 库位于额外目录，给构建命令加 `-L` 指向已探测的库路径，并用该 SDK 的运行环境解析 `libmusart`。

op_probe.mu 参数为 `mode rows cols repeats`，单位为元素或迭代数。

| 模式 | 输入和输出 | 算法账本 |
|---|---|---|
| `empty` | 用 `1 1`，发射一线程空核 | 只取发射地板，`parity=null` |
| `copy` | `N=rows*cols`，拷贝 FP32 | `F=0, Q=8*N` |
| `axpy` | `N=rows*cols`，`0.5*x+y` | `F=2*N, Q=12*N` |
| `fma` | `N=rows` 个元素，各做 `cols` 轮四路 FP32 FMA | `F=N*(8*cols+6), Q=8*N`，加 6 计入初始化与汇总 |
| `transpose` | 连续 `rows×cols` FP32 转置并以连续输出存储 | `Q=8*N` 为逻辑字节，事务开销另证 |
| `row_sum` | 每行一个精确的 FP32 和，`rows` 个输出 | `Q=4*(N+rows)`，基线每线程串行扫一行 |
| `blend` | 两段执行 `0.5*x+0.25` | `Q_min=8*N, Q_impl=16*N`，中间缓冲读写共 `8*N` |

程序先打印真实 runtime 设备索引、卡型及总线 ID，然后输出一行 JSON。每次 7 组，`event_us` 和 `wall_us` 均为每次算子的 µs。事件包络可能包括多发之间的间隔，墙钟含同步完成，发射前复制和末尾校验在计时外。每个非空模式全量对拍，期望 `parity=true`、`max_abs_diff=0`、`nonfinite=0`，退出码 0。错误退出 2 或 3。计时为 0 的采样低于量具分辨率时增加 repeats。

K2 先完成净运行。根据本机 `mcu --help` 选符号过滤、采样/停发次数和可导出的 section。如环境支持常见过滤参数，单独运行以下采集。

```sh
mcu -k 'regex:probe_transpose' -o build/transpose.mcu-rep \
  ./build/op-probe transpose 4096 4096 1
```

检查报表里确有 `probe_transpose` 和实际 grid/block。检查目标退出及完整 JSON。其他题替换样例、符号和参数。采集时的时间单列。

## CUDA 迁移输入

migration.cu 有三种可分别迁移的操作和独立 CPU oracle。目标是用 MUSA 工具链编译、仅在 S5000 跑迁移结果。保持 `fixture.hpp`、CPU oracle 和输出字段，目标 JSON 的设备改成真实 `musa:0`。如持有 CUDA 环境，原版可用 `nvcc -O3 -std=c++17 samples/migration.cu -o build/cuda-original` 补充跨平台对拍。

| 参数 | 契约 |
|---|---|
| `bias_relu 4097` | `max(x-0.125,0)`，核尾块、负数和阈值；`n=0` 走零发射 |
| `affine_ptx 8193` | FP32 单次舍入的 `fma(x,1+2^-23,-1)`，首个用例结果必须为 `-2^-46` |
| `warp_sum 513` | 固定每 32 个逻辑元素求和，末组对缺位作零填充；`n=513` 时核 17 个输出 |

CUDA 参考样例的数值契约覆盖这组有限值 fixture。正式迁移按实际输入域补 IEEE 特殊值、布局和并发边界。

## 最小正确性与微基准

先按`musa-environment-check`（环境探测）确认单张空闲 S5000、前置 `0 MiB` 和工具可用。从授权作业目录中的仓根运行。

```sh
mkdir -p build
mcc -O3 -std=c++17 --offload-arch=mp_31 samples/clip-vector.mu -lmusart -o build/clip-vector
python3 bench/check-clip-vector.py build/clip-vector
```

C++ 样例实现有限 FP32 `clip(x, -2, 2)`，输入输出互不重叠，偏移单位是 FP32 元素。可单独运行 `build/clip-vector 1031 1 0` 检查只偏移输入。独立 CPU 判据和输出哨兵覆盖全部有效元素与输出缓冲保护区。设备 kernel 写路径标记，检查通过后才报告路由和元素数。每个非空用例含 5 对 `[baseline_us, candidate_us]` 设备事件样本，中位数由校验器复算。两臂每次发射都写标记，批次以首末事件为窗，`8*N` 是每调用的输入输出逻辑字节（设备标记另计）。[编译取证](../references/s5000-memory-codegen.md#从-ir-到实际指令)给出同 flags 的 IR 与汇编命令。

Triton 样例需要当前解释器能加载配套的 torch、torch_musa 与 Triton MUSA 后端。它验证同一有限值语义，使用 mask 处理尾部，以设备事件报告单路径读数。

```sh
TRITON_INTERPRET=0 TRITON_CACHE_DIR="$PWD/build/triton-cache" \
  XDG_CACHE_HOME="$PWD/build/cache" python3 samples/clip-triton.py
```

JIT 与主机提交条件与 Native 版本不同，两份日志各自查看。取数后清理作业产物并用 `mthreads-gmi` 核对同卡的 `0 MiB`。
