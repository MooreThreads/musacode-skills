---
name: musa-sglang-multicard
description: |
  Launch and verify single-node multi-GPU large model serving (TP/PP + MCCL communication and balanced VRAM cleanup) on MUSA servers.
  在单机多卡 MUSA 服务器上拉起大模型分布式推理服务，核验卡间显存均衡、MCCL 通信与停服清场。
  Triggers: "MUSA multi-GPU serving", "SGLang tensor parallel MUSA", "MCCL", "单机多卡大模型", "MUSA 多卡推理"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: sglang
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 技能 8：单机多卡大模型拉起与分布式显存/通信校验

> **状态：待多卡目标 MUSA 主机验证**
> 说明：单机多卡（`参考样例`）仍是「模型拉起」场景的交付能力之一，前提为用户自有多卡 MUSA 目标 MUSA 主机（`mthreads-gmi` 可见 GPU 卡数 `>= 2`）。当前公共验证池为单卡，本技能随骨架与规范入仓，待在多卡目标 MUSA 主机上完成端到端实测验证。

## 按需参考

- `mthreads-gmi` 可查可见卡数与显存，通信问题可查互联拓扑和 MCCL 环境。
- 单卡显存不足或用户需要多卡时，可按可用卡数选择 `--tp <N>`。MUSA SGLang 支持矩阵可作模型兼容性参考。
- 已带 `--disable-piecewise-cuda-graph` 时，再关闭 decode graph 可能退到全 eager。可按任务查看各卡显存分配。
- 按记录的 `PID` 停止本任务启动的服务。退出时短暂的 MCCL watchdog `invalid-device-ordinal` 可能只是退出噪声，`mthreads-gmi` 可用于查看各卡实际释放情况。
