# torch_musa 与 SGLang 速查

## PyTorch 设备不一致

当算子报 `Expected all tensors to be on the same device`，出错算子的参数、buffer、输入，以及动态创建的索引、mask 和常量的设备都有助于定位。可参考 `musa-device-mismatch`。仅在允许时用输入同设备创建临时张量。需要 CPU 参考时可用独立路径。导入或设备初始化失败可查 [分层](../failure-layers.md)。

## OOM 与进程被杀

真实 `OutOfMemoryError` 可发生在加载、预填充、解码或并发请求分配阶段。`mthreads-gmi` 的进程占用和失败前已有分配统计有助于区分自身容量、别的进程或缓存；进程 exit 137 另看有权限的 cgroup `memory.events` 与内核日志，单独判断是否被宿主或容器内存限制杀死。参考 `musa-oom-first-aid` 缩小复现。显存不足与 `status: 3` / `no device` 的定位路径见 [设备访问](driver-and-devices.md#容器无法枚举或初始化)。不终止其他用户进程。

## SGLang 已健康但请求失败

`GET /health` 返回 200，真实请求仍超时或输出退化时，启动日志里的 model、dtype、backend、设备与报错请求时间可用于定位。已有结果可离线检查，请求产生推理前须授权。需要复现时，可用相同 tokenizer、最短有效输入和固定采样设置。失败可能与模型或后端初始化、显存预算及 KV cache、请求格式或实际采样结果有关。单变量缩减上下文、并发或批大小只作为获授权后的实验。别用健康端点、端口连通或静默 CPU fallback 作为 GPU 成功证据。

## Transformers 远程模型代码加载失败

在使用 `trust_remote_code=True` 的老模型仓中，新版 `transformers` 可能依次暴露不同层的兼容问题。用故障入口的解释器记录 `transformers` 包版本和解析路径。对照已缓存模型的准确 revision、`config.json`（尤其是 `auto_map` 和 `is_decoder`）及自定义模块的导入和调用位置。

| 首错 | 核对位置 |
|---|---|
| `transformers.onnx` 缺失、`find_pruneable_heads_and_indices` 导入失败 | 比较模型导入表与当前包导出的入口，核对模型声明或历史跑通的版本。 |
| `is_decoder` 属性缺失、找不到 `get_head_mask` | 核自定义 config、模型基类与调用方的契约，包括属性默认值和 mask 形状。 |
| `meta tensor` 无法复制或迁移 | 查失败对象是参数还是 buffer，以及 device map 和低内存加载路径。若当前版本和设备放置支持且主存充足，可在隔离环境用 `low_cpu_mem_usage=False` 对照。仍失败时检查 checkpoint 是否覆盖相关参数、非持久 buffer 是否正确初始化。 |

已知兼容的版本组合可在隔离环境锁定。必须保留新版时，可按同一 revision 评估垫片，选查 import、config、权重与 buffer 或固定输入的最小输出。若需评估自定义代码，可查已缓存源码。

- 历史实测经验还记录过低内存开关对未初始化 buffer 无效的案例，本次任务未复测。

## SGLang 图捕获与重编译上限

`FailOnRecompileLimitHit: recompile_limit reached with fullgraph=True` 表示重编译次数达到上限。首错堆栈与实际参数可区分 prefill、decode 或请求编译。可查分段图设置、输入或 batch 形状及 guard 失败。若需验证图路径，可按当前构建的帮助确认限制捕获尺寸或关闭对应图路径的选项，固定一个 shape 对照开关和实际生效的后端。

加载阶段可看已加载的分片计数，图捕获阶段可看已完成的 shape 或批大小，首个请求可按同一请求 ID 关联提交、首包与完成。需要区分慢启动与停滞时，可用 30 秒读取现有日志，长阶段隔 30–60 秒比较进度。启动上限沿用任务约定。

- 阶段区分参考历史实测经验，采样间隔为排查参考。

## SGLang 异常退出后仍占卡

服务被 `SIGKILL` 后，现场可能留下 GPU 进程表中的 `sglang::detokenizer`（常见约 `41 MiB`）和 `PPID=1` 下的 `multiprocessing.resource_tracker`。先将设备进程表和对应 PID namespace 的 `ps` 对齐，按 PID、启动时间、UID、命令行和原任务进程组分别确认归属。用设备进程表判断谁持有显存，`PPID=1` 只说明进程已被接管。

按任务权限逐个核销身份已确认的残留。若需确认清场，可用两个进程的状态、目标 UUID 的 `mthreads-gmi` 进程表和启动前后的显存对照。归属不清的进程保留 PID 和观测交给维护方。

- 以上为现场排查总结的异常退出指纹。本次任务未制造退出或终止进程。
