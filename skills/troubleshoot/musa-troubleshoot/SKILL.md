---
name: musa-troubleshoot
description: |
  Diagnose MUSA GPU driver, container, dynamic library (libmusa/soname), Python ABI, OOM, and runtime errors from screenshots, logs, or live host inspection.
  根据截图、日志或现场只读探测，系统排查 MUSA 驱动、容器挂载、动态库 (libmusa/soname)、Python ABI、框架报错与 OOM 问题。
  Triggers: "MUSA troubleshoot", "libmusa error", "MUSA container GPU", "MUSA 报错排查", "MUSA 故障诊断", "MUSA FAQ"
metadata:
  version: "1.0.0"
  category: troubleshoot
  framework: general
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# MUSA 故障排查与运行时诊断

处理 MUSA 驱动、容器注入、动态链接库、Python ABI、框架运行报错以及输出异常排查，交付有证据支撑的根因诊断、待验证分支与最小复现步骤。首次模型拉起请使用 `musa-model-bringup`，代码迁移请使用 `musa-cuda-migration`，性能调优请使用 `musa-perf-tuning`。

## 排查原则（Probe-First & 只读先行）

1. **先证据，后动作**：先区分宿主机、容器、Python 进程与目标设备，收集首条报错、退出码、驱动/设备节点、`libmusa` 符号链接及包安装来源。
2. **只读优先，变更前确认**：只读查询（`mthreads-gmi`、`ldd`、`pip show`、查日志）可直接执行；**写文件、安装/卸载包、修改容器配置、重启服务或启动 GPU 负载前，必须先请用户明确确认影响范围与回退方案**。
3. **保护基础环境**：确需验证依赖修复时，优先使用独立 `venv` 或临时目录，绝不随意覆盖系统驱动或基础 `torch` / `torch_musa` / `numpy`。
4. **证据边界诚实**：已注册 Execution Provider、进程存活、显存增长与退出码 0 各有不同证据边界；静默 CPU fallback 不得判定为 MUSA 正常执行。

## 诊断路由

| 问题形态 | 执行入口 | 配合参考 / 技能 |
|---|---|---|
| 截图或日志离线问诊 | [截图与日志问诊](references/workflows/screenshot-triage.md) → [FAQ 索引](references/faq/README.md) | `musa-error-triage` |
| 主机 / 容器 / 驱动 / 动态库现场排查 | [只读预检](references/workflows/preflight-probe.md) → [运行时分层诊断](references/workflows/host-diagnostics.md) | `musa-environment-check`、`musa-oom-first-aid`、[ELF 依赖检查脚本](scripts/elf-deps.sh)、[Python 包来源探针](scripts/python-origin-probe.py) |
| 常见报错速查 FAQ | [FAQ 索引](references/faq/README.md) → [故障分层](references/failure-layers.md) → [运行证据链](references/runtime-evidence.md) | [MUSA 软件栈分层](references/musa-software-stack.md)、[torch_musa 基础](references/torch-musa-basics.md) |
| 精度差异与推理结果异常 | [只读预检](references/workflows/preflight-probe.md) → `musa-precision-bisect` | `musa-cpu-parity`、`musa-device-mismatch` |

## 收口与交付

- 使用 [诊断报告模板](templates/report-template.md)（纯日志问诊参考 [离线日志报告样例](templates/log-only-report.md)）明确区分 **已确认 / 候选假设 / 待验证项**。
- 使用 [三段式复现模板](templates/user-repro-3steps.md) 交付最小复现命令；退出任何 GPU 复现进程后确认显存恢复至 `0 MiB`（或共享卡原有基线）。
