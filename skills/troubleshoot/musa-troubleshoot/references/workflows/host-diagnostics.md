# 机器问题排查

主机诊断先做一轮只读检查，对比宿主与容器的设备节点、驱动状态、Python 包和当前占用，给出原因分支及后续核验建议。其他请求可按实际症状选用下表。

| 症状 | 可用证据 | 验证分支 |
|---|---|---|
| 宿主列卡失败 | `mthreads-gmi`、`lsmod`、`lspci -D -d 1ed5:`、有权限时在用户给定时间段读取内核日志 | 对上已加载模块、设备枚举及驱动库。区分驱动栈失配与集群模式，见 [驱动与容器权限](../faq/driver-and-devices.md) |
| 宿主能列卡、容器初始化失败 | 容器设备节点、当前用户 `id`、实际容器的 `docker inspect --format '{{.HostConfig.Runtime}} {{json .HostConfig.Devices}}' "$CONTAINER"`（仅宿主已授权且有权限） | 节点缺失、cgroup/Unix 权限、库注入是候选原因。只读取指定字段，避免吐出环境配置中的凭据 |
| `--target` 或 user site 遮蔽 | 同一个解释器的 `find_spec` 结果、`sys.path` 以及经脱敏的 `PYTHONPATH` / `LD_LIBRARY_PATH` 路径 | `python3 -B -s` 对照 user site，单命令 `env -u PYTHONPATH python3 -B -s` 进一步区分额外 target。涉及原生库时可查加载器证据，见 [版本与 ABI](../faq/package-and-abi.md) |
| `OutOfMemoryError` | 原命令失败阶段、请求形状、既有内存统计和 `mthreads-gmi` 进程基线 | 参考 `musa-oom-first-aid`。需要验证容量假设时，可单独改变 batch、分辨率或上下文。设备枚举失败转设备分支 |
| 超时、疑似挂死或占卡 | 任务 PID、启动时间与业务进度。可按需比较两次进度 | OS 进程、容器 PID 和设备进程表的对应关系见[运行证据](../runtime-evidence.md#取数与退出)。固件复位前后关联见 [ORT 运行期](../faq/ort-runtime.md) |
| ORT 没报错但疑走 CPU | 实际 Python 包路径、真实 session provider 及原始回退提示 | 按 [故障分层](../failure-layers.md)核对节点执行。仅有注册列表时留待验证 |

驱动、容器 runtime、镜像 SDK 和原生引擎是四个独立的兼容层。系统级或集群级修复由维护方处理，可参考设备、内核、制品、维护窗口、回滚包与业务归属。隔离验证可用已授权的新环境和相同输入。

## 复现缺少公开依赖时

授权后的复现可用用户指定缓存。公开权重的单流镜像候选为 ModelScope、hf-mirror 和公开上游。公开 Python 依赖可用清华 PyPI 镜像或公开源。下载可设探测上限和单流重试。制品可核对来源、模型 revision、架构、ABI、大小或已发布的 SHA256。独立环境或会话专属目录可避免覆盖基础解释器及 `torch`、`torch_musa`、`numpy`。
