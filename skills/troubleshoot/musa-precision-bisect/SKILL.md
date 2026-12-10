---
name: musa-precision-bisect
description: |
  Bisect numerical discrepancies, NaN/Inf overflows, stale buffers, or reduction-axis mismatches between MUSA and CPU/reference GPU outputs using controlled single-variable tests.
  用固定输入、真实设备证据和单变量对照，二分定位 MUSA 与 CPU/参考 GPU 之间的精度差异、NaN/Inf 溢出、陈旧输入或归约轴异常。
  Triggers: "MUSA precision bisect", "NaN on MUSA", "accuracy mismatch MUSA", "MUSA 精度定位", "精度二分排查", "输出不一致"
metadata:
  version: "1.0.0"
  category: troubleshoot
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 精度与推理异常定位

1. **锁输入与执行路径。** 锁定模型/权重、预处理输入（形状、dtype、布局、哈希）、运行设备和开关、输出顺序与后处理。自回归先用相同 tokenizer、采样配置或 greedy 和相同前缀。保留可重现异常的最小输入。用户只给参考 GPU 时收同源的参考输出；没拿到对照的运行只作为诊断。
2. **验证参考健康。** 先检查原参考能重复且符合语义，再用 CPU FP32、参考 GPU 或数学解析值比较。PyTorch 导出场景先比原 PyTorch 和 ORT CPU 验导出，再比同一 ONNX 的 MUSA 和 CPU 路径。参考 `musa-cpu-parity` 与 `musa-device-mismatch`。获得 GPU 授权后才跑微型复现，并按照 [故障分层](references/failure-layers.md)确认目标算子实际执行。
3. **结构门先行。** 比较输出集合、形状和 dtype 契约。对预期有限的输出，NaN/Inf 或应变化却恒零立刻列为异常。允许非有限的任务核对位置和种类。离散标签、整数 token 做逐项一致性，连续量用预先定锚的绝对/相对误差及阈值，cosine 只补充方向信息。框或音频使用对应业务指标并保留结构检查。按输出 × 精度档 × 形状定锚，缺锚标明，阈值在看结果前冻结。
4. **只改一项。** 检查引擎日志、优化图、真实 EP / dtype / 张量去向。先按预处理、模型、后处理分段。对可比较的中间边界查两端输入与输出，逐次缩小可疑区间。多分支、非单调或图改写时交叉核前驱与别名，从首个可见坏点回溯首次不安全窄化、错误输入或状态污染。两端都溢出时追踪在哪个下游算子分叉。每步只改变输入、精度、图或运行状态中的一项。
5. **最小化并验回原路径。** 用指定 dtype/shape/axes 等构造最小复现，记录好坏输出、差异和证据。区分首轮、同 session 重跑和进程重开。若插桩、同步或导出中间结果使错消失，只把它当作定位线索；修复验收须回到原图、原执行设置及同样触发条件。用已知正常、注入非有限或幅值突变的样例覆盖判据。新进程或 GPU 执行必须在授权范围内，清理后核本次显存。

## NaN、陈旧输入、归约轴的快速判别

用同一输入和阶段名记录两端的 shape、dtype、非有限计数和首个异常索引。核对输入变化是否应改变所选输出。只查看已有张量或读取用户摘录时，先用现成证据缩小边界。

| 信号 | 一次有区分力的检查 | 结论边界 |
|---|---|---|
| 输出 NaN/Inf | 找首个由有限变为非有限的边界，保留输入和高精度中间值。仅把该段在运算前提升精度，复跑相同输入 | 若首次 Inf 在 FP16 平方、后续 `Inf/Inf` 变 NaN，FP32 控制有限，支持该点溢出。溢出后再 cast 保留已有 Inf。 |
| 两轮输入变了，输出不变 | 用预期输出必变的 A/B，核对第二轮源 buffer 和执行端实际读到的 tensor。只改变绑定或快照更新 | 旧绑定与新绑定分叉支持陈旧副本。若执行端确已读新值，转查同步、图重放状态及后续算子。 |
| ID 或归约形状异常 | 显式记录输入维度语义、`axis` 或 `dim`、`keepdims` 等配置。用非方形、无并列极值的小张量核对输出形状和参考索引 | 形状与参考轴都先过门。两端共享同一处后处理时独立校验轴语义。 |

[samples/precision_repro.py](scripts/precision_repro.py) 包含三个确定性小样例。先用 CPU 看固定判据。经授权且设备通过预检后，将相同命令的设备改为 `musa:0` 并记录前后卡态。

```sh
(
  for fixture in overflow stale axis; do
    python3 -B samples/precision_repro.py "$fixture" --device cpu || exit "$?"
  done
)
```

预期 `overflow` 首次平方有 1 个 Inf，输出有 1 个 NaN，FP32 控制有限。预期 `stale` 的更新后源对应求和值为 6，原快照仍给 0，刷新后给 6。预期 `axis` 的 dim=0 给 `[1, 0, 1]`，dim=1 给 `[1, 0]`。

## 出处与验证状态

- [已实测] 仓内 `samples/precision_repro.py` 的三个合成夹具在MTT S5000 和同环境 CPU 对照均执行。夹具覆盖固定输入和算子上的诊断信号。
- [未验证] 用户模型的输入绑定、图优化和精度效果需在原入口复验。对照方法依据共享库 `musa-cpu-parity`、[ORT 运行期 FAQ](references/ort-runtime.md) 。
