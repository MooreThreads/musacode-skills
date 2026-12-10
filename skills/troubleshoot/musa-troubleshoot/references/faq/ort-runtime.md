# ORT 运行期异常

## 静默 CPU 回退

出现 `Failed to load library libonnxruntime_providers_musa.so` 和 `Falling back to ['CPUExecutionProvider']`，且真实 session 只列 CPU 时，整个 MUSA EP 未激活。以首个加载错误定向。若是 `libmusart.so.*` 找不到，按 [SDK soname](package-and-abi.md#sdk-soname)鉴别路径与 ABI；若是驱动库过短，查 [实际驱动库](libmusa.md)。只在必要且获授权时，对单条命令补已验证的 SDK 搜索目录，或改用兼容镜像。复测可用同模型的实际 session 和[节点执行证据](../failure-layers.md#确认-musa-是否真的执行)。整 EP 回退和少量节点分配到 CPU 是两种现象，后者可能与算子、dtype 或内存边界有关。

## ConvTranspose GEMM 日志

`RunBwdData ... NOT_SUPPORTED ... GEMM` 表明该算法不支持当前卷积配置。若 Run 成功、输出有限且同输入对照达标，并确认目标算子实际执行，可能已使用其他 GPU 算法。若紧跟 `Non-zero status code returned while running ConvTranspose node`，shape、stride、pads、dtype、分组和算法可用于定位。需要时可按授权做最小算子对照。CPU 只作明确标注的参考。按进程调日志级别可减少噪声；降噪不构成修复。

## Graph 重放失败

固件 watchdog 日志显示 `gpu-fw hang` 及复位，同时间之后 `Command Graph` 报 `invalid argument`，且业务输出计数停滞，支持复位后图句柄失效。可用 `journalctl -k --since "$START_TIME" --no-pager` 与本次业务日志判读，根据实际故障时间设变量。端口仍开时工作线程可能已退出。经授权重建 session 及其 binding、图和设备内存，或重启本应用。需要确认恢复时，可用实际请求或业务进度复核。无 watchdog 时间关联时继续定位，不按通用错误串推定固件故障。

## session 生命周期

首个 session 正常，同一进程销毁它后，新 session 的 Run 报 `err 400 = invalid resource handle`，候选为流和算子句柄生命周期失配，栈上的 Softmax/Pooling 可能只暴露此前遗留错误。经授权可按需用同模型、输入和进程设置对照单 session 复用、销毁后新建或两个 session 并存。配套升级可参考引擎版本和修复说明，并在授权的隔离环境验证。可暂用复用 session 或在资源允许时保留并存作为已验证条件下的规避，不建议盲加 sleep，也禁止未经许可直接重置 GPU 卡。

## IOBinding 输入更新不生效

固定 binding 后，即使更新源 buffer，跨 memory domain 的输入仍可能是绑定时的拷贝；来自 CPU 分配或算子要求 host-memory 的输入都可能触发。会话日志及优化图里的目标输入与 `MemcpyFromHost` 可辅助判断，无拷贝日志不排除只有主机消费者。获授权后可用两份预期输出不同的固定输入对照原地写与重绑。可在更新完成后重新绑定该输入并核同步；只有明确目标内存域时，才用同域内存避免复制。升级引擎可能改变节点分配和绑定语义。

## Reduce 静默全零

`ReduceSum`、`ReduceMean` 等返回成功但结果与非零预期不符。实际 muDNN/SDK、EP、dtype、axes、keepdims 与 stream 属性可用于定位。需要验证时，可用固定非零输入对照 CPU，或比较原异步路径和显式前置同步的结果，仅对授权的单卡最小复现执行。若结果随流依赖条件变化，可进一步核对匹配的运行库版本。避免将该模式泛化到所有构建，避免全局同步掩盖错误或影响图捕获。
