# 原始样例与验证接口

每个子目录是一份独立的 CUDA 原始输入。写入权限只给复制出的候选目录。七份代码样例的 `workflow.py` 提供原用户入口（`--device`、`--variant`）和等价性检查接口（`run(inputs, device)` 返回字典）。验证器只从原始样例生成 `make_inputs(0/1)` 并走其 CPU 对照分支。样例使用确定性整数或小数构造输入，无需外网、权重和 CUDA 参考机。

| 样例 | 源入口 | 重点 |
|---|---|---|
| [m1-image](m1-image/) | `python workflow.py` | 双线性缩放、归一化和模型设备 |
| [m1-ranking](m1-ranking/) | `python workflow.py` | 非连续输入、设备索引和离散输出 |
| [m1-amp](m1-amp/) | `python workflow.py` | FP16 autocast 区域与 FP32 统计 |
| [m1-stream-handoff](m1-stream-handoff/) | `python workflow.py` | 双流事件交接与带偏移的视图 |
| [m2-sensor](m2-sensor/) | `python -m pipeline.workflow` | 模型参数、buffer、临时张量、布尔告警 |
| [m2-attention](m2-attention/) | `python -m pipeline.workflow` | CUDA 专用注意力分支、因果 mask 和布局 |
| [m2-affine](m2-affine/) | `python -m pipeline.workflow` | 原包名、原生扩展与 build/import/device 闭环 |
| [m-other-abi](m-other-abi/) | 查看合成[日志](m-other-abi/runtime.log.txt) | 静态诊断 CPU 架构与 ELF 不匹配 |

所有代码样例支持 `--device cpu` 获得 CPU 参考。原 CUDA 分支需匹配的 CUDA 环境。注意力样例的原 CUDA 分支另外需要支持 FP16 Flash Attention 的 CUDA GPU。扩展仓库需先构建再执行设备分支，CPU 分支无需 SDK 或 GPU。
