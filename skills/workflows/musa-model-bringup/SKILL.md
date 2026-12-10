---
name: musa-model-bringup
description: |
  End-to-end open-source AI model bringup workflow on Moore Threads MUSA GPUs: environment preflight, mirror-first weight verification, engine routing (PyTorch / SGLang / ONNX Runtime MUSA), anti-fake-green output validation, and triage.
  摩尔线程 MUSA GPU 开源模型端到端拉起总控：涵盖环境预检、镜像优先权重核验、引擎路由（PyTorch / SGLang / ORT-MUSA）、防假绿输出验真与报错分诊。
  Triggers: "MUSA model bringup", "bring up model on MUSA", "run LLM on MUSA", "MUSA 模型拉起", "MUSA 跑通开源模型"
metadata:
  version: "1.0.0"
  category: workflows
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# MUSA 模型拉起端到端工作流

在 MUSA GPU 上完成开源模型拉起、参考配置复现、推理服务启动或 ONNX Runtime MUSA 验证，默认单机单卡，遵循 **Probe-First（先探测）**、**Mirror-First（镜像优先）** 与 **Anti-Fake-Green（真实输出验真）** 原则。

## 一、底座探测与权重核验

1. 先按 [环境与运行时预检](references/workflows/preflight-probe.md) 核对 GPU 卡型、驱动、Python ABI 与引擎版本。
2. 按 [权重获取与身份核验](references/workflows/identity-verify.md) 查验本地快照路径；缺快照时按 [镜像预取策略](references/knowledge/mirror-prefetch.md) 配合 [镜像下载脚本](scripts/mirror_download.py) 获取。
3. 需补充纯 Python 依赖时严格遵守 [依赖隔离分级](references/knowledge/extra-deps-tiers.md)，严禁覆盖基础 `torch`、`torch_musa`、`sglang` 与 `numpy`。

## 二、引擎选择与场景路由

详细选型依据见 [引擎路由指南](references/knowledge/engine-routing.md) 与 [单卡快速冒烟](references/knowledge/engine-quickstart.md)。

| 场景 | 执行路径 | 验收判据 |
|---|---|---|
| PyTorch / HF 单卡离线推理 | [预检](references/workflows/preflight-probe.md) → [身份核验](references/workflows/identity-verify.md) → `musa-pytorch-bringup` → [防假绿门](references/workflows/anti-fake-green.md) | `musa:0` 真实输出 + 权重加载报告无核心层缺失 |
| 已知参考配置复现 | [预检](references/workflows/preflight-probe.md) → [身份核验](references/workflows/identity-verify.md) → [参考配置复现](references/workflows/card-reproduce.md) → [防假绿门](references/workflows/anti-fake-green.md) | 当前环境复现通过，满足模型卡输出判据（参考 [参考模型清单](references/reference-cards.md)） |
| SGLang 推理服务拉起与样例验证 | [预检](references/workflows/preflight-probe.md) → [身份核验](references/workflows/identity-verify.md) → `musa-sglang-lifecycle` → [防假绿门](references/workflows/anti-fake-green.md) | `/health` 200 + 真实 API 响应 + 停服显存归零 |
| ONNX Runtime MUSA 推理 | [预检](references/workflows/preflight-probe.md) → `musa-ort-bringup` → [防假绿门](references/workflows/anti-fake-green.md) | 主要计算节点落 MUSA EP + 必要时做同源精度对照（严格无回退仅在用户明确要求时开启） |
| 单机多卡大模型拉起 | [预检](references/workflows/preflight-probe.md) → `musa-sglang-multicard` | 多卡显存均衡、MCCL 正常与全卡清场 |
| 拉起报错分诊 | [报错根因分诊](references/workflows/triage-escalation.md) | 对照 [常见故障清单](references/knowledge/pitfalls.md) 定位首个硬阻塞，深入排查转 `musa-troubleshoot` |

## 三、输出验真与交付

- 多模态/文本/语音/向量输出质检使用 [输出验真指南](references/knowledge/output-smoke.md) 与 [输出探针脚本](scripts/probe_outputs.py)。
- 下载与拉起分开计时；单个已定位兼容点最多做 3 轮单变量隔离对照，未收敛即止损分诊。
- 交付使用 [拉起报告模板](templates/report-template.md) 与 [三段式复现模板](templates/user-repro-3steps.md)，退出进程后复核显存归零。
