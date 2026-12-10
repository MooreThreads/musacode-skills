---
name: musa-cuda-migration
description: |
  End-to-end migration workflow for porting CUDA scripts and repositories to MUSA GPUs while preserving entry-point semantics, numerical equivalence, and reproducible verification.
  将已有 CUDA 脚本或开源仓库端到端迁移适配到 MUSA 单卡，保留原入口与业务语义，交付可复跑的源码差异与数值验收证据。
  Triggers: "CUDA to MUSA migration", "port CUDA repo to MUSA", "CUDA migration verification", "CUDA 迁移 MUSA", "CUDA 仓库适配"
metadata:
  version: "1.0.0"
  category: workflows
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# CUDA 到 MUSA 迁移适配工作流

将已有的 CUDA 脚本或代码仓库迁到单卡 MUSA，保留原入口与业务语义，交付可复跑的源码 patch 与验收证据。自定义 CUDA Kernel 改写、内联 PTX 和深度算子调优请使用 `musa-cuda-kernel-port` / `musa-kernel-opt`。

## 输入与前置检查

1. 核实源脚本或仓库、原始运行命令、commit/文件哈希、样例输入、权重和已有参考输出；在独立可写目录保留原样对照。
2. 先执行 [单卡迁移预检](references/workflows/preflight-probe.md)，以目标进程实际可见的设备、驱动、Python、MUSA SDK 与缓存为准。
3. 避免覆盖基础环境中的 `torch`、`torch_musa` 与 `numpy`；纯 Python 依赖优先在独立虚拟环境中安装。

## 迁移路由

| 任务形态 | 核心流程 | 配合参考 / 技能 |
|---|---|---|
| 单文件 CUDA 推理或验证脚本迁移 | [单文件脚本迁移](references/workflows/script-migration.md) | `musa-pytorch-port`、[CUDA 到 MUSA 速查](references/knowledge/cuda-to-musa.md) |
| CUDA 仓库端到端迁移 | [仓库迁移](references/workflows/repo-migration.md) | 涉及 C++/CUDA 扩展时用 `musa-extension-integration` 与 [运行链路边界](references/knowledge/runtime-boundaries.md) |
| 切换至 ONNX Runtime MUSA 入口 | `musa-onnx-migration` | `musa-ort-bringup`、[运行链路边界](references/knowledge/runtime-boundaries.md) |
| 异步流、视图布局或 AMP 精度问题 | [流、布局与精度](references/knowledge/async-layout-precision.md) | 精度异常深入定位转 `musa-precision-bisect` |
| 所有迁移任务的统一验收与收口 | [迁移验收](references/workflows/migration-verification.md) → [交付复核](references/workflows/delivery-check.md) | [证据与判定门](references/knowledge/evidence-gates.md) |

## 验收与交付

- 必须跑通原命令对应的真实主路径并验证设备生效，在无调试插桩状态下复跑。
- 迁移自定义扩展/算子且存在同卡原生等价表达式时，主数值对拍须在同一 MUSA 设备上按全部目标 dtype 完成，不得仅用 CPU 对照替代。
- 交付 [迁移报告模板](templates/report-template.md)、[三段式复现模板](templates/user-repro-3steps.md) 及最小可应用 patch；独占空闲卡运行前后核验显存归零。
- 最小迁移样例见 [demo/README.md](demo/README.md)。
