# 故障分层

相似的报错可能出在不同层。按原文可查 [FAQ 索引](faq/README.md)。共享库的 `references/musa-software-stack.md` 和 `references/torch-musa-basics.md` 涵盖栈分层与框架基础。

| 层 | 常见信号 | 区分依据 |
|---|---|---|
| 构建和制品 | CMake 版本过低、缺离线前置、制品身份不明 | 用实际工具版本、编译配置、目标架构和制品摘要关联 |
| Python 导入和原生加载 | `ModuleNotFoundError`、`GLIBCXX_*`、`file too short` | 同一解释器的模块路径，loader 实际解析的 ELF、架构、符号和依赖 |
| 宿主、容器和权限 | `CreatePlatform failed`、枚举无设备、节点权限拒绝 | 宿主设备、创建时注入、当前用户权限与进程内映射对应不同证据 |
| EP 启用和节点分配 | `Falling back to ['CPUExecutionProvider']`、部分节点在 CPU | 编译注册、session 激活、目标节点真执行三项分开；见下节 |
| 算子、图、进程生命周期 | 某节点抛错、仅优化图失败、重建 session 后句柄出错 | 首条异常可定位阶段。需要区分执行条件时，可固定 shape/dtype/opset，按授权选择原图/禁用相关优化、单算子/全图或单轮/多轮对照。单例与套件差异可能受冷启动和套件设置影响 |
| 结果与状态 | 输出全零、偶发 NaN、两份输入结果不变、端口活但无产出 | `musa-precision-bisect`有同源参考、非有限值和输出变化的判读方法。端口可用时，业务完成计数可用于判断是否仍有产出 |

## 确认 MUSA 是否真的执行

- ORT 的 `get_available_providers` 证实构建声明，`session.get_providers` 核查 session 激活。二者都无法单独证明目标节点在卡上执行。保留建 session 时 provider 加载异常和 fallback 提示。
- 用 MUSA 为目标创建 session 时，实际 provider 列表可识别构造期整体回退。若用户要求核实目标节点，获授权后可用 verbose placement 或运行 profile。当前版本支持时，严格节点分配选项如 `session.disable_cpu_ep_fallback` 可用于额外验证。运行期禁用重试不能追回构造期已经发生的 fallback。仅允许显式 CPU 路径时写清是参考端。
- PyTorch 的模型参数、buffer、输入与输出设备可用于判读，已知正确结果的实际算子可验证执行。SGLang 的实际 backend 日志与用户请求结果可关联执行，`/health` 只表示接口健康。GPU 进程显存证明资源归属，需结合实际执行证据。
- 主症状是显存不足时区分设备 OOM、CPU RSS 被限额杀死、建 context 失败。超时前后的进度、PID、退出和资源记录可区分启动成功与计算完成。
