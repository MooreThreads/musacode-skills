# 机器问题排查

先按[预检](preflight-probe.md)确认目标和用户范围。目标 MUSA 主机 通道只读取证。设备测试、写入及变更须照入口授权门获得明确确认。

| 症状 | 首轮证据 | 验证分支 |
|---|---|---|
| 宿主列卡失败 | `mthreads-gmi`、`lsmod`、`lspci -D -d 1ed5:`、有权限时在用户给定时间段读取内核日志 | 对上已加载模块、设备枚举及驱动库。区分驱动栈失配与集群模式，见 [驱动与容器权限](../faq/driver-and-devices.md) |
| 宿主能列卡、容器初始化失败 | 容器设备节点、当前用户 `id`、实际容器的 `docker inspect --format '{{.HostConfig.Runtime}} {{json .HostConfig.Devices}}' "$CONTAINER"`（仅宿主已授权且有权限） | 节点缺失、cgroup/Unix 权限、库注入分别核对。只读取指定字段，避免吐出环境配置中的凭据 |
| `--target` 或 user site 遮蔽 | 同一个解释器的 `find_spec` 结果、`sys.path` 以及经脱敏的 `PYTHONPATH` / `LD_LIBRARY_PATH` 路径 | 先用 `python3 -B -s` 对照 user site，再对单命令 `env -u PYTHONPATH python3 -B -s` 以区分额外 target。原生库用加载器证据单独核验，见 [版本与 ABI](../faq/package-and-abi.md) |
| `OutOfMemoryError` | 原命令失败阶段、请求形状、既有内存统计和 `mthreads-gmi` 进程基线 | 参考 `musa-oom-first-aid`。单变量改变 batch、分辨率或上下文。设备枚举失败转设备分支 |
| 超时、疑似挂死或占卡 | 与任务关联的 PID、启动时间和业务进度两次采样，区分 OS 进程、容器 PID 和设备进程表 | 仅追踪本次进程，不向既有进程发信号。固件复位前后关联见 [ORT 运行期](../faq/ort-runtime.md) |
| ORT 没报错但疑走 CPU | 实际 Python 包路径、真实 session provider 及原始回退提示 | 按 [故障分层](../failure-layers.md)核对节点执行。仅有注册列表时留待验证 |

用户同意变更前，报告应包含观察、差异、作用点及回滚方式。宿主驱动、容器 runtime、镜像 SDK 和原生引擎各自核对。系统级或集群级修复由维护方按设备、内核和兼容矩阵选匹配制品，确认维护窗口、回滚包及业务归属后实施。以新建的授权测试环境和同输入验收修复。回收只针对本次创建的进程，按显存收口记录结果。
