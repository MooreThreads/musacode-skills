# 引擎分流路由表（Probe-First）

依据先探测到的本机能力与模型仓库自身结构决定执行引擎，不预设固定镜像：

| 优先级 / 条件 | 目标引擎 | 路由判据 | 首读技能 |
|---|---|---|---|
| 用户/卡片明确指定 ONNX 或 `T7` 场景 | **ONNX Runtime MUSA (`ort-musa`)** | 仓库含 `.onnx`，或用户要求导出 ONNX 上 MUSA EP 跑通与对比 | `musa-ort-bringup`（skills/09-ort-musa-bringup/SKILL.md） |
| 需要常驻 HTTP API 服务（`T4` / `T5`）或标准大模型推理 | **SGLang MUSA (`sglang`)** | `python3 -c 'import sglang'` 可用且架构受 SGLang 原生或 Transformers 回退支持 | `musa-sglang-lifecycle`（skills/05-sglang-lifecycle/SKILL.md） |
| 用户明确需要 vLLM 且已有兼容的 MUSA 发布环境 | **vLLM-MUSA** | 核对镜像与模型架构支持，执行独立冒烟 **[未验证]** | [快速冒烟与出处](engine-quickstart.md) |
| 单卡直跑、模态专用模型（Audio / Diffusers / Timm / 时序 / 视觉编码器 / SGLang 不支持的文本模型） | **PyTorch (`torch_musa`)** | 探测存在兼容版本的 `torch` + `torch_musa` | `musa-pytorch-bringup`（skills/03-pytorch-bringup/SKILL.md） |
| 报错诊断与阻塞分诊 | **通用排障子技能** | 出现加载失败、算子缺口、NaN 发散、服务崩溃或静默回退 | [skills/07-triage-escalation/SKILL.md](../workflows/triage-escalation.md) |
| 多卡意图且探测出可用卡数 >= 2（`待多卡 MUSA 主机 验证`） | **单机多卡** | 用户自有机器存在 `>= 2` 张可用 MUSA 卡 | `musa-sglang-multicard`（skills/08-multicard-bringup/SKILL.md） |

## 回退原则
1. SGLang 原生加载失败或静默回退到 Transformers 后报错时，立即检查能否切回 `torch_musa` 单卡脚本（若任务仅要求拉起模型而非强制 HTTP 服务）。
2. PyTorch 生态出现难以绕行的纯图/算子阻塞时，若模型支持合法导出 `opset=17` ONNX，可评估是否由用户改用 ONNX Runtime MUSA 路径验证（禁止擅自变更题目规定引擎而伪报原路通过）。
