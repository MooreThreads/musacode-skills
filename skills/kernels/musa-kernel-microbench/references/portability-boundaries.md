---
source: nvidia-ptx-isa+kernel-port-kit+precision-notes@2026-11-29
---

# PTX、warp 与数值语义迁移

先从原指令取出可检查的契约。至少锁定操作数类型、舍入、饱和或 FTZ、端序与访存宽度、参与 lane、同步作用域、原子顺序和边界。把适用域写到报告和守卫条件里。

| 目标 SDK 证据 | 下一步 |
|---|---|
| 有明确语义等价的 intrinsic | 以本机头文件和文档为准，用真实 TU flags 编译最小符号，核 IR/汇编，然后上卡跑反例和全量判据 |
| 目标编译器拒绝 inline PTX 指令或约束 | 留第一条诊断、SDK、目标架构和最短编译命令。按契约试目标 SDK intrinsic、可移植表达式、现有设备原语或独立 kernel |
| 目标只能通过更通用实现保语义 | 报告实际设备路径、适用域、额外读写与同步，重新测精度与速度 |
| 参考契约、目标工具或作用域证据不足 | 标为 `[未验证]`。列卡型、SDK、首个阻塞、可复跑片段和下一项验证 |

- FMA 的单次舍入应由 `fmaf` 或有明确契约的目标原语表达。若原路径要求两次舍入，单独核分步参考和编译器 contraction 配置。使用抵消例识别二者，额外覆盖 NaN、Inf、次正规数和有符号零时先规定处理语义。
- `shfl.sync` 有参与 mask、源 lane、逻辑分组和收敛约束。把固定逻辑组与硬件 warp 宽度分开；完整组、部分组、跨组和空输入分别对拍。若 shuffle 难以证明，优先用安全的 shared-memory 块内归约或拆成有序 launch。
- 给精确契约保留逐项精确判据。对允许不同运算顺序的浮点路径，预先按误差预算设绝对、相对或 ULP 容差，对零附近使用有意义的绝对门。各实现分别比高精度独立参考，另报彼此差异和非有限值。高精度参考可以走独立实现，先核其 dtype、注册和实际后端。
- 最小变体成功后，回到真实调用路径验证符号、dtype/shape 守卫、流和 fallback 计数。记录编译、真设备正确性、性能各自的证据。

## 出处与验证

- [已实测] 2026-11-29 MTT S5000，`mcc` 5.3.0、`mp_31`。最小 C++ TU 的 CUDA `fma.rn.f32` inline asm 报 `couldn't allocate output register for constraint 'f'`，`fmaf` 对照编译通过。此探针只编译，运行时舍入和其他指令仍需各自验证。原指令语义见 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 和 [Inline PTX Assembly](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html)。
- [已实测] 历史 KB 原子笔记《bit-exact 断言改 ULP 容差》（2026-08-06，FP32 约 1 ULP 差异，两臂相对 FP64 参照误差一致）和《FP32参考臂不能盲继承低精度融合开关》（2026-11-14，FP32 融合入口报 dtype 错，改高精度参考执行路径后通过对应门）。
- [未验证] 仓内迁移样例给出 FMA 抵消输入及逻辑 warp 尾部的参考；本轮未在 Stage 跑该迁移样例，也未验证任何通用 PTX 替换表。
