# 引擎路由

按用户要求、模型格式和实际可用的引擎选路。

| 条件 | 目标引擎 | 路由判据 | 按需查阅 |
|---|---|---|---|
| 用户明确指定 ONNX Runtime 推理场景 | **ONNX Runtime MUSA (`ort-musa`)** | 仓库含 `.onnx`，或用户要求导出 ONNX 上 MUSA EP 跑通与对比 | `musa-ort-bringup` |
| 需要 HTTP API 服务（推理服务）或标准大模型推理 | **SGLang MUSA (`sglang`)** | `python3 -c 'import sglang'` 可用于探测，架构可用原生或 Transformers 回退路径 | `musa-sglang-lifecycle` |
| 用户明确需要 vLLM 且已有兼容的 MUSA 发布环境 | **vLLM-MUSA** | 镜像与模型兼容时可按需冒烟 | [快速冒烟与出处](engine-quickstart.md) |
| 单卡直跑、模态专用模型（Audio / Diffusers / Timm / 时序 / 视觉编码器 / SGLang 不支持的文本模型） | **PyTorch (`torch_musa`)** | 环境需有兼容的 `torch` + `torch_musa` | `musa-pytorch-bringup` |
| 报错诊断与阻塞分诊 | **通用排障子技能** | 出现加载失败、算子缺口、NaN 发散、服务崩溃或静默回退 | [references/workflows/triage-escalation.md](../workflows/triage-escalation.md) |
| 多卡意图且探测出可用卡数 >= 2（`待多卡目标 MUSA 主机验证`） | **单机多卡** | 用户自有机器存在 `>= 2` 张可用 MUSA 卡 | `musa-sglang-multicard` |

## 回退原则
1. SGLang 原生加载失败或回退到 Transformers 后报错时，若任务只需离线运行，可用 `torch_musa` 单卡脚本。
2. PyTorch 生态出现难以绕行的纯图/算子阻塞时，若模型支持合法导出 `opset=17` ONNX，可评估是否由用户改用 ONNX Runtime MUSA 路径验证（禁止擅自变更题目规定引擎而伪报原路通过）。
