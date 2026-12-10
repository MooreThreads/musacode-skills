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

> **状态：待多卡 MUSA 主机 验证**
> 说明：单机多卡仍是「模型拉起」场景的交付能力之一，前提为用户自有多卡 MUSA 目标 MUSA 主机（`mthreads-gmi` 可见 GPU 卡数 `>= 2`）。当前公共验证池为单卡，本技能随骨架与规范入仓，待在多卡 MUSA 主机 上完成端到端实测验证。

## 预期执行步骤（Probe >= 2 张卡时启用）
1. **多卡拓扑探测**：运行 `mthreads-gmi` 核验可用卡数量、每卡显存及互联拓扑；探测 MCCL 通信环境变量。
2. **TP/PP 并行度决策**：仅在单卡显存确实不足或用户明确要求多卡验证时，按卡数设定 `--tp <N>`；注意 SGLang 支持矩阵仅作先验（MoE 小模型单卡足够时不必强开 TP）。
3. **SGLang 多卡启服与请求验证**：记录主端口与各卡显存分配均衡情况；参考已知长尾问题：若同时带 `--disable-piecewise-cuda-graph`，避免盲目再关 decode graph 退化为全 eager。
4. **多卡优雅停服与 MCCL 噪声甄别**：按记录 `PID` 停止主进程后，若退出日志出现短暂 MCCL watchdog `invalid-device-ordinal` 属于已知退出噪声，最终以全部 `0..N-1` 号卡 `mthreads-gmi` 显存回 `0 MiB` 为唯一清场准出标准。
