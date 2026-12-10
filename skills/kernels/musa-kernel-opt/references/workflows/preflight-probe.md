# 算子运行环境

共享索引有 `musa-environment-check` 和 `musa-gpu-inspect`。

- 在授权的空闲卡上运行。容器可见序号可能与物理卡序号不同，可用 `mthreads-gmi` 的 UUID 或总线 ID 与 runtime 核实同一张卡。算子分析与移植任务完成后均须保留显存清理记录。
- Native 构建用 `command -v mcc`、`mcc --version` 查编译器。运行库需是真实 MUSA runtime，开发 stub 或空文件不能替代。Python 扩展需匹配当前解释器与 PyTorch ABI。已有可用工具链和缓存可直接复用。
- 可选做法：追查兼容性或环境问题时记录 `uname -m`、驱动版本、SDK include/链接路径与 Python 装包路径，或用非零输入做 smoke 并查同步错误。缺公开依赖时可用清华 PyPI、ModelScope、hf-mirror 或官方源，安装在授权任务目录。
- 环境和依赖改动留在任务目录，保持系统工具和共享依赖原样。保护已有 torch、torch_musa、numpy、SDK、驱动、系统包和启动服务。结束后只收本任务进程。记录环境时去掉私人路径，遇到阻塞如实写明首个错误。见[故障分流](../pitfalls.md)。

## 目标 MUSA 主机命令

产品会话的目标 MUSA 主机和授权依会话绑定。以下子命令接会话提供的 CLI，裸机复现直接运行 `--` 后的本机命令。

| 子命令 | 用途 |
|---|---|
| `ls` | 查询授权目标 MUSA 主机及在线状态 |
| `run <runner> -- '<command>'` | 运行限时命令，脚本可用会话文件传输 |
| `status <task_id>` / `logs <task_id>` / `wait <task_id>` | 查询运行状态、日志和终态 |
| `cancel <task_id>` | 只停止本次任务 |

目标进程退出、超时、取消和会话通道失败含义不同。断线时可查原任务 ID。

## 在目标 MUSA 主机核验源码

用户指定目标 MUSA 主机上的绝对路径时，以本次会话绑定的目标 MUSA 主机为准。本地不可见或只搜目标 MUSA 主机的 `$HOME` 无命中，无法据此判断目标绝对路径缺失。遇到路径问题，如实报告目标侧的缺失、不可读或输出截断。可选做法：对原字面路径用 `test -e "$source_path"`、`sed -n '1,$p' "$source_path"`，长文件可分段读取。扩展目录可从构建入口定位参与编译的源文件和头文件。

- 出处为 2026-11-29 。此路径核验流程未在目标 MUSA 主机复跑。
