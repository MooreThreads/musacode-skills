# 单卡性能任务探测

可按需选用以下探针，定位设备、路径或 ABI 问题。用户要求严谨结论时，可用相应探针补充证据。

- 设备身份可参考工作区 `musa-environment-check` 和 `musa-gpu-inspect`。容器逻辑 0 可能映射到其他物理卡，实际卡数、UUID 或 PCI 标识可用于确认映射。独占卡的空闲读数包括显存 0 MiB、无计算进程和空闲利用率。需要排除瞬时变化时可重复采样。
- 入口解释器的实际模块路径、构建标识和加载库可区分同名但不同环境的运行栈。Torch 的参数、输入和输出 device，ORT 的实际节点分派，以及 SGLang 的启动回显、响应和工作进程都能提供设备线索。已知有效输出或工作区 `musa-cpu-parity` 的 CPU/FP32 对照可作数值参考。
- 同版本缓存与权重可以复用。缺公开权重时，ModelScope、hf-mirror 是可选来源，切源以许可、revision、分片和校验值一致为前提。纯 Python 依赖可用公开 PyPI 镜像装在任务隔离环境。ORT-MUSA 用与架构、Python ABI、驱动和 NumPy ABI 匹配的官方公开发行物。

## 目标 MUSA 主机路径、Shell 和设备探针

依据 S5000 目标 MUSA 主机调优交接（2026-11-29）。目标 MUSA 主机的退出码可辅助诊断路径与 Shell 问题。

- 对用户提供的绝对路径，有疑问时可在目标 MUSA 主机上用带引号的原值执行 `test -e "$asset_path"`。`test -f`、`test -d` 或 `test -r` 可按需检查类型与可读性。文件是否存在取决于目标 MUSA 主机，保留原路径前缀。
- MTT S5000 非交互入口是 `/bin/sh`（dash），不支持 `set -o pipefail` 或 `${PIPESTATUS[0]}`。POSIX 命令可单独取 `$?`，分隔线用 `printf '%s\n' '---'`。用到上述 Bash 特性时显式用 `bash script.sh`。
- `mthreads-gmi 2.3.3` 查单卡用 `mthreads-gmi -q -i "$idx"`，也可按该版本帮助加 `--json`。用 `mthreads-gmi -L` 对照卡 UUID，识别 `(UUID : <uuid>)` 中冒号两侧空格和无 `GPU-` 前缀的 UUID。
- `ps -p "$pid" -o pid=,pgid=,args=` 可核已记录的自有 PID，`mthreads-gmi` 提供目标卡进程、显存与利用率。

## 目标 MUSA 主机命令速查

工具名以会话帮助为准。`ls` 列出可见目标 MUSA 主机，`run <runner> -- <command>` 执行短命令，`run <runner> --detach -- <command>` 返回任务 ID。`status <id>`、`logs <id>`、`wait <id>` 查询该任务的状态、输出与退出码，`cancel <id>` 可取消自己提交的任务。会话交付目录为 `work/out/`。
