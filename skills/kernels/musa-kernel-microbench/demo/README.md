# 单卡样例

样例输入由 [fixture.hpp](fixture.hpp) 生成，使用 FP32 确定性小数值与独立 CPU 参考。命令从授权任务目录的仓根运行。需要清理记录时参见入口。

## MUSA 样例

样例目标是已授权的单张空闲 S5000。 `mp_31` 选项以本机编译器支持为准。

```sh
set -eu
mthreads-gmi
mcc --version
mkdir -p build
mcc -O3 -std=c++17 --offload-arch=mp_31 demo/op_probe.mu -lmusart -o build/op-probe
./build/op-probe copy 1 4097 10
mthreads-gmi
```

如 SDK 库位于额外目录，给构建命令加 `-L` 指向已探测的库路径，并用该 SDK 的运行环境解析 `libmusart`。

[op_probe.mu](op_probe.mu) 参数为 `mode rows cols repeats`，单位为元素或迭代数。

| 模式 | 输入和输出 | 算法账本 |
|---|---|---|
| `empty` | 用 `1 1`，发射一线程空核 | 只取发射地板，`parity=null` |
| `copy` | `N=rows*cols`，拷贝 FP32 | `F=0, Q=8*N` |
| `axpy` | `N=rows*cols`，`0.5*x+y` | `F=2*N, Q=12*N` |
| `fma` | `N=rows` 个元素，各做 `cols` 轮四路 FP32 FMA | `F=N*(8*cols+6), Q=8*N`，加 6 计入初始化与汇总 |
| `transpose` | 连续 `rows×cols` FP32 转置并以连续输出存储 | `Q=8*N` 为逻辑字节，事务开销另证 |
| `row_sum` | 每行一个精确的 FP32 和，`rows` 个输出 | `Q=4*(N+rows)`，基线每线程串行扫一行 |
| `blend` | 两段执行 `0.5*x+0.25` | `Q_min=8*N, Q_impl=16*N`，中间缓冲读写共 `8*N` |

程序先打印真实 runtime 设备索引、卡型及总线 ID，然后输出一行 JSON。每次 7 组，`event_us` 和 `wall_us` 均为每次算子的 µs。事件包络可能包括多发之间的间隔，墙钟含同步完成，发射前复制和末尾校验在计时外。每个非空模式全量对拍，期望 `parity=true`、`max_abs_diff=0`、`nonfinite=0`，退出码 0。错误退出 2 或 3。低于计时分辨率而出现 0 时，可增加 repeats。

同构建 IR/汇编取证见[编译取证](../references/s5000-memory-codegen.md#从-ir-到实际指令)。需额外取计数器时，可按本机 `mcu --help` 选择符号过滤、采样/停发次数与 section。

```sh
mcu -k 'regex:probe_transpose' -o build/transpose.mcu-rep \
  ./build/op-probe transpose 4096 4096 1
```

采集报表可核 `probe_transpose`、grid/block、退出状态及 JSON。其他负载按样例参数替换符号和输入。采集耗时受 profiler 影响。

## CUDA 迁移输入

`migration.cu` 有三种可分别迁移的操作和独立 CPU oracle。独立 MUSA 版本可沿用 `fixture.hpp`、CPU oracle 和输出字段，设备字段以实际运行时为准。可选：有 CUDA 环境时，用 `nvcc -O3 -std=c++17 musa-cuda-kernel-port`（`demo/migration.cu`） -o build/cuda-original` 编译原版补跨平台对拍。

| 参数 | 契约 |
|---|---|
| `bias_relu 4097` | `max(x-0.125,0)`，核尾块、负数和阈值；`n=0` 走零发射 |
| `affine_ptx 8193` | FP32 单次舍入的 `fma(x,1+2^-23,-1)`，首个用例结果必须为 `-2^-46` |
| `warp_sum 513` | 固定每 32 个逻辑元素求和，末组对缺位作零填充；`n=513` 时核 17 个输出 |

CUDA 参考样例的数值契约覆盖这组有限值 fixture。IEEE 特殊值、布局和并发边界可按用户请求补测。

## 最小正确性与微基准

在授权的空闲卡上可运行以下 C++ 样例。工具链与设备诊断见`环境探测`。

```sh
mkdir -p build
mcc -O3 -std=c++17 --offload-arch=mp_31 demo/clip-vector.mu -lmusart -o build/clip-vector
python3 bench/check-clip-vector.py build/clip-vector
```

[C++ 样例](clip-vector.mu)实现有限 FP32 `clip(x, -2, 2)`，输入输出互不重叠，偏移单位是 FP32 元素。可单独运行 `build/clip-vector 1031 1 0` 检查只偏移输入。独立 CPU 判据和输出哨兵覆盖全部有效元素与输出缓冲保护区。设备 kernel 写路径标记，检查通过后才报告路由和元素数。每个非空用例含 5 对 `[baseline_us, candidate_us]` 设备事件样本，中位数由校验器复算。两臂每次发射都写标记，批次以首末事件为窗，`8*N` 是每调用的输入输出逻辑字节（设备标记另计）。[编译取证](../references/s5000-memory-codegen.md#从-ir-到实际指令)给出同 flags 的 IR 与汇编命令。

[Triton 样例](clip-triton.py)需要当前解释器能加载配套的 torch、torch_musa 与 Triton MUSA 后端。它验证同一有限值语义，使用 mask 处理尾部，以设备事件报告单路径读数。

```sh
TRITON_INTERPRET=0 TRITON_CACHE_DIR="$PWD/build/triton-cache" \
  XDG_CACHE_HOME="$PWD/build/cache" python3 demo/clip-triton.py
```

JIT 与主机提交条件和 Native 版本不同。只清理本次作业资源，`mthreads-gmi` 可查退出后显存。
