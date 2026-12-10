---
source: 端到端推理分层与 GPU 访问排查@2026-11-28
---

# 故障分层

从最早的失败阶段选下一项能证伪的检查。若已有错误串，先查 FAQ 索引。

| 层 | 常见信号 | 区分依据 |
|---|---|---|
| 构建和制品 | CMake 版本过低、缺离线前置、制品身份不明 | 用实际工具版本、编译配置、目标架构和制品摘要关联 |
| Python 导入和原生加载 | `ModuleNotFoundError`、`GLIBCXX_*`、`file too short` | 同一解释器的模块路径，loader 实际解析的 ELF、架构、符号和依赖 |
| 宿主、容器和权限 | `CreatePlatform failed`、枚举无设备、节点权限拒绝 | 宿主设备 → 创建时注入 → 当前用户可访问 → 进程内映射；逐层保留反证 |
| EP 启用和节点分配 | `Falling back to ['CPUExecutionProvider']`、部分节点在 CPU | 编译注册、session 激活、目标节点真执行三项分开；见下节 |
| 算子、图、进程生命周期 | 某节点抛错、仅优化图失败、重建 session 后句柄出错 | 记录第一条异常，固定 shape/dtype/opset，按授权做原图/禁用相关优化、单算子/全图、单轮/多轮单变量对照。若单测误差只在单例出现，核同一二进制的冷启动与常规套件设置后再归因 |
| 结果与状态 | 输出全零、偶发 NaN、两份输入结果不变、端口活但无产出 | 固定同源参考，检查非有限及输出变化，按 `musa-precision-bisect`（精度二分）缩小边界，查业务完成计数 |

## 确认 MUSA 是否真的执行

- ORT 的 `get_available_providers()` 证实构建声明，`session.get_providers()` 核查 session 激活。二者都无法单独证明目标节点在卡上执行。保留建 session 时 provider 加载异常和 fallback 提示。
- 以 MUSA 为目标创建 session 后立即检查生效 provider，拒绝构造期整体回退。若已授权验证，确认当前版本支持严格节点分配门（如 `session.disable_cpu_ep_fallback`），或用 verbose placement/已授权的运行 profile 核对目标节点。运行期禁用重试不能追回构造期已经发生的 fallback。仅允许显式 CPU 路径时写清是参考端。
- PyTorch 核对模型参数、buffer、输入与输出设备，再验证一个已知正确结果的实际算子。SGLang 同时核对实际 backend 日志与用户请求结果，`/health` 只表示接口健康。GPU 进程显存证明资源归属，需结合实际执行证据。
- 主症状是显存不足时区分设备 OOM、CPU RSS 被限额杀死、建 context 失败。超时前后核对进度、PID、退出与运行资源，禁止将已启动当作计算完成。
