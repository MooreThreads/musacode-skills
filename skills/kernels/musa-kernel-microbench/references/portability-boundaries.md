# PTX、warp 与数值语义迁移

原指令契约可能涉及类型、舍入、饱和或 FTZ、端序、访存宽度、参与 lane、同步作用域、原子顺序和边界。迁移保留实际适用的数值与并发语义。

| 目标 SDK 证据 | 下一步 |
|---|---|
| 有明确语义等价的 intrinsic | 以本机头文件的类型与语义为准。可选用最小 TU、真实 flags 与 IR/汇编定位编译行为 |
| 目标编译器拒绝 inline PTX 指令或约束 | 保留首个诊断。可按契约试目标 intrinsic、可移植表达式、现有设备原语或独立 kernel |
| 目标只能通过更通用实现保语义 | 依据目标输入对拍数值。额外读写、同步及性能可按需求测量 |
| 参考契约、目标工具或作用域证据不足 | 标为 ``，如实写明首个阻塞 |

- `fmaf` 表达 FMA 单次舍入。两次舍入取决于分步运算和编译器 contraction 配置，抵消例可区分。NaN、Inf、次正规数和有符号零按实际数值契约覆盖。
- `shfl.sync` 有参与 mask、源 lane、逻辑分组和收敛约束。固定逻辑组与硬件 warp 宽度独立。partial warp 的有效 lane 取决于 mask、逻辑组和尾部；可用 shared-memory 块内归约或有序 launch 保语义。
- 对允许不同运算顺序的浮点路径，可按契约选绝对、相对或 ULP 容差；零附近的比较可用绝对误差。用户要求更细对照时，可把两臂各自与高精度独立参考比较，再看彼此差异和非有限值。高精度参考的 dtype、注册与实际后端会影响结果。
- 可选做法：涉及原框架接入时，可用实际调用验证符号、dtype/shape 守卫、流和 fallback 计数。

## 出处与验证

- 2026-11-29 MTT S5000，`mcc` 5.3.0、`mp_31`。最小 C++ TU 的 CUDA `fma.rn.f32` inline asm 报 `couldn't allocate output register for constraint 'f'`，`fmaf` 对照编译通过。此探针只编译，运行时舍入和其他指令仍需各自验证。原指令语义见 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 和 [Inline PTX Assembly](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html)。
- 历史 KB 原子笔记《bit-exact 断言改 ULP 容差》（2026-08-06，FP32 约 1 ULP 差异，两臂相对 FP64 参照误差一致）和《FP32参考臂不能盲继承低精度融合开关》（2026-11-14，FP32 融合入口报 dtype 错，改高精度参考执行路径后通过对应门）。
- [仓内迁移样例](../demo/README.md)给出 FMA 抵消输入及逻辑 warp 尾部的参考；本次任务未在 MTT S5000 跑该迁移样例，也未验证任何通用 PTX 替换表。
