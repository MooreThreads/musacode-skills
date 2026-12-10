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

精度二分可用 `overflow` 样例在 CPU 和 MUSA 单卡对照同一份输入的中间结果，定位首个异常点，给出已验证的修复思路与清场记录。下表可按实际问题选用。

## 对照能回答什么

| 疑问 | 可用对照 |
|---|---|
| 输入和路径是否可比 | 权重、预处理、输入 shape/dtype/布局/哈希、设备与开关、输出顺序和后处理都可能影响可比性。自回归可复用同一 tokenizer、前缀和采样设置或用 greedy。 |
| 参考是否可靠 | 可重复且符合语义的 CPU FP32、同源参考 GPU 输出或数学解析值。PyTorch 导出异常可比较原 PyTorch 与 ORT CPU；同一 ONNX 的 MUSA 与 CPU 对照用于区分执行端差异。实际算子路径见[故障分层](references/failure-layers.md)，共享库有 `musa-cpu-parity` 与 `musa-device-mismatch`。 |
| 输出契约是否匹配 | 输出集合、形状、dtype、非有限值及其位置。需量化差异时，离散标签和整数 token 可逐项比较，连续值可用绝对/相对误差阈值或 cosine，框和音频可用相应业务指标。 |
| 首个分叉在哪 | 对比预处理、模型和后处理的中间边界，结合优化图、真实 EP、dtype 和张量去向。图改写或多分支会改变可比较的节点，可从首个异常输出回溯前驱、别名或窄化点。两边都溢出时，查后续哪个算子首次分叉。 |
| 状态或插桩是否改变现象 | 首轮、同 session 重跑与进程重开状态可能不同。插桩、同步或导出中间值后异常消失时，可用原图、原设置和原触发条件复核。 |

## NaN、陈旧输入、归约轴的快速判别

比较同一输入的中间结果时，shape、dtype、非有限计数和首个异常索引有助于定位。怀疑输入更新失效时，可选预期会改变所选输出的输入。已有张量或摘录也可用于缩小边界。

| 信号 | 一次有区分力的检查 | 结论边界 |
|---|---|---|
| 输出 NaN/Inf | 可查首个由有限变为非有限的边界。验证溢出修复时，可只把该段在运算前提升精度，用相同输入比较 | 若首次 Inf 在 FP16 平方、后续 `Inf/Inf` 变 NaN，FP32 控制有限，支持该点溢出。溢出后再 cast 保留已有 Inf。 |
| 两轮输入变了，输出不变 | 可用预期输出必变的 A/B 比较源 buffer 与执行端读值。也可单独改变绑定或快照更新 | 旧绑定与新绑定分叉支持陈旧副本。若执行端确已读新值，转查同步、图重放状态及后续算子。 |
| ID 或归约形状异常 | 维度语义、`axis` 或 `dim`、`keepdims` 可用来解释输出形状。非方形、无并列极值的小张量可用于对照输出形状和参考索引 | 比较实际形状与参考轴。共用后处理可能让两端出现同样的轴错误。 |

[scripts/precision_repro.py](scripts/precision_repro.py) 包含三个确定性小样例。在仓根用 `python3 -B scripts/precision_repro.py overflow --device cpu` 运行该溢出样例的 CPU 端。获 GPU 执行授权且确认设备绑定后，可改用 `--device musa:0` 对照。若用户需要复验全部夹具，可用下方命令。

```sh
(
  for fixture in overflow stale axis; do
    python3 -B scripts/precision_repro.py "$fixture" --device cpu || exit "$?"
  done
)
```

预期 `overflow` 首次平方有 1 个 Inf，输出有 1 个 NaN，FP32 控制有限。预期 `stale` 的更新后源对应求和值为 6，原快照仍给 0，刷新后给 6。预期 `axis` 的 dim=0 给 `[1, 0, 1]`，dim=1 给 `[1, 0]`。

## 出处与验证状态

- 仓内 `scripts/precision_repro.py` 的三个合成夹具在本次 MTT S5000 和同环境 CPU 对照均执行。夹具覆盖固定输入和算子上的诊断信号。
- 用户模型的输入绑定、图优化和精度效果尚未验证。对照方法依据共享库 `musa-cpu-parity`、[ORT 运行期 FAQ](references/ort-runtime.md) 。
