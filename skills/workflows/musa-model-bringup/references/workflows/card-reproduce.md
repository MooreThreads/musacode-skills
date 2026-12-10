# 技能 4：模型库任务规范复现（参考样例）

## 适用场景
用户在 多模态推理 挑选模型库任务规范后，服务端会把任务规范配方（`cardBlock`）注入提示词中要求在当前机器复现。

## 参考样例 交付

- 按注入配方使用模型 ID、引擎、精度、关键开关、依赖与输入输出判据，验证输出和显存，交付环境探测差异、实测结果与可独立运行脚本。出处为 参考样例 的 `cardBlock` 输入约定及 `场景入口`。
- 用户给出的绝对路径按 [目标 MUSA 主机路径查验](preflight-probe.md#绑定-runner-的路径查验)，例如 `test -e "$abs_path"`。引用路径时保留引号，不拼接 `$HOME`。本地沙箱报错不能作为目标 MUSA 主机缺件证据。任务规范历史路径仅作来源参考。
- 按配方选用 `musa-pytorch-bringup`、`musa-sglang-lifecycle` 或 `musa-ort-bringup`。缺快照可参考 [镜像预取](../knowledge/mirror-prefetch.md)。
- 脚本可用 `--model-dir`、`--input` 或环境变量传模型与输入，见 [可选复现模板](../../templates/user-repro-3steps.md)。参数传递出处为 2026-11-29 MTT S5000 的合成分类脚本。
