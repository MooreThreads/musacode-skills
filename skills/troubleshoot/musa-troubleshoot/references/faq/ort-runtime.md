---
source: ORT MUSA EP 与推理异常 FAQ@2026-11-28
---

# ORT 运行期异常

## 静默 CPU 回退

出现 `Failed to load library libonnxruntime_providers_musa.so` 和 `Falling back to ['CPUExecutionProvider']`，且真实 session 只列 CPU 时，整个 MUSA EP 未激活。以首个加载错误定向。若是 `libmusart.so.*` 找不到，按 SDK soname鉴别路径与 ABI；若是驱动库过短，查 [实际驱动库](libmusa.md)。只在必要且获授权时，对单条命令补已验证的 SDK 搜索目录，或改用兼容镜像。复测用相同模型、实际 session 和[节点执行证据](../failure-layers.md#确认-musa-是否真的执行)。整 EP 回退和少量节点分配到 CPU 是两种现象，后者需查算子/dtype/内存边界。

## ConvTranspose GEMM 日志

`RunBwdData ... NOT_SUPPORTED ... GEMM` 表明该算法不支持当前卷积配置。若 Run 成功、输出有限且同输入对照达标，并确认目标算子实际执行，可能已使用其他 GPU 算法。若紧跟 `Non-zero status code returned while running ConvTranspose node`，记录 shape、stride、pads、dtype、分组和算法，按授权做最小算子对照。CPU 只作明确标注的参考。保存原始日志，再考虑按进程调日志级别；降噪不构成修复。

## Graph 重放失败

固件 watchdog 日志显示 `gpu-fw hang` 及复位，同时间之后 `Command Graph` 报 `invalid argument`，且业务输出计数停滞，支持复位后图句柄失效。先查 `journalctl -k --since "$START_TIME" --no-pager` 与本次业务日志，根据实际故障时间设变量。区分业务工作线程退而端口仍开与整个设备失效。先保全证据，经授权重建 session 及其 binding、图和设备内存，或重启本应用。用实际请求及业务进度复核。无 watchdog 时间关联时继续定位，不按通用错误串推定固件故障。

## session 生命周期

首个 session 正常，同一进程销毁它后，新 session 的 Run 报 `err 400 = invalid resource handle`，候选为流和算子句柄生命周期失配，栈上的 Softmax/Pooling 可能只暴露此前遗留错误。经授权用受影响的同一模型、输入和进程设置对照：单 session 复用、销毁后新建、两个 session 同时存活。把首次构造崩溃、图重放失败和 OOM 单独判断。检查实际引擎版本及修复说明，在隔离环境验证配套升级；暂用复用 session 或在资源允许时保留并存作为已验证条件下的规避，禁止盲加 sleep 或重置卡。

## IOBinding 输入更新不生效

固定 binding 后，即使更新源 buffer，跨 memory domain 的输入仍可能是绑定时的拷贝；来自 CPU 分配或算子要求 host-memory 的输入都可能触发。查会话日志及优化图里的目标输入与 `MemcpyFromHost`，无拷贝日志不排除只有主机消费者。经授权用两份本应改变输出的固定输入对照原地写与重新绑定。更新完成后重新绑定该输入并核同步；只有明确目标内存域时，才用同域内存避免复制。升级引擎可能改变节点分配，仍需验证绑定语义。

## Reduce 静默全零

`ReduceSum`、`ReduceMean` 等返回成功但结果与非零预期不符。记录实际 muDNN/SDK、EP、dtype、axes、keepdims 与 stream 属性。先用固定非零输入对照 CPU；保留原异步生产到归约路径，再将显式前置同步作为一条诊断对照，仅对授权的单卡最小复现执行。若红绿跟流依赖条件变化，再提交证据验证匹配的运行库版本。避免将该模式泛化到所有构建，避免全局同步掩盖错误或影响图捕获。
