# 单卡性能任务探测

1. 使用 `musa-environment-check`（MUSA 环境自检） 和 `musa-gpu-inspect`（GPU 状态）。对照 目标 MUSA 主机 实际逻辑卡数、设备 UUID 或 PCI 标识与授权物理卡。容器的逻辑 0 需独立验证。开始前以两次监控读数确认 0 MiB、无计算进程和空闲利用率。
2. 用运行入口的解释器记录版本、实际模块文件、驱动、框架构建标识、加载库和模型/Tokenizer 版本。Torch 核对参数、输入、输出上卡。ORT 核对真实节点分派。SGLang 查配置回显、真实响应和工作进程。优先从已经成功的原始命令冻结基线。
3. 按下方步骤在目标 MUSA 主机 核对用户给出的绝对路径，再从程序现有缓存配置与模型库找同版本资产。缺权重时按镜像优先单流下载，核对模型版本、分片与校验值。先重用已探测的运行时；新增依赖用独立环境或任务目录，注意 wheel 架构、Python ABI、驱动和 NumPy ABI。用真实 `--help` 与加载结果选择参数。
4. 从已能跑通的最小真实输入取一份输出作为参考；记录值域、形状、dtype 和语义检查。读回 `musa-cpu-parity`（CPU 对照） 决定是否另设 CPU/FP32 参考。无法重现用户的正确输出时先暂停性能比较。
5. 开跑前明确时间预算、采样口径与回滚命令。只停止自己创建的任务或服务，短轮退出时也检查设备清场。遇到无人可释放的资源冲突，保存读数后返回阻塞。

## 目标 MUSA 主机 路径、Shell 和设备探针

[未验证] 依据 S5000 目标 MUSA 主机 调优交接（2026-11-29）。路径和 Shell 步骤保留目标 MUSA 主机 的退出码。

- 用户给了脚本、模型或数据的绝对路径时，将原值作为单个带引号的参数，在目标 MUSA 主机 执行 `test -e "$asset_path"`。这里的 `asset_path` 是用户原值。存在后再按用途查 `test -f`、`test -d` 或 `test -r`。由目标 MUSA 主机 的读数判断存在性，保持路径前缀原样。
- Stage 非交互入口是 `/bin/sh`（dash）。使用 POSIX 语法，命令单独取 `$?`，分隔线写 `printf '%s\n' '---'`。需要 `set -o pipefail` 或 `${PIPESTATUS[0]}` 的脚本显式用 `bash script.sh`，并确认 Bash 可用。
- `mthreads-gmi 2.3.3` 查单卡用 `mthreads-gmi -q -i "$idx"`，也可按该版本帮助加 `--json`。用 `mthreads-gmi -L` 对照卡 UUID，识别 `(UUID : <uuid>)` 中冒号两侧空格和无 `GPU-` 前缀的 UUID。该版本采用 `-q -i` 查询接口。
- 进程自查用 `ps -p "$pid" -o pid=,pgid=,args=` 核对已记录的自有 PID，同时用 `mthreads-gmi` 读取目标卡进程、显存与利用率。
