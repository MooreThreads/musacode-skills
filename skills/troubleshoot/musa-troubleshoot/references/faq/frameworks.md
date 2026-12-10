---
source: 单卡推理运行状态与环境排查基线@2026-11-28
---

# torch_musa 与 SGLang 速查

## PyTorch 设备不一致

当算子报 `Expected all tensors to be on the same device`，先记录出错算子的参数、buffer 和实际输入设备。动态创建的索引、mask 和常量也查。按 `musa-device-mismatch` 操作；仅在允许时用输入同设备创建临时张量，保留 CPU 参考的独立路径。导入或设备初始化失败先查 [分层](../failure-layers.md)。

## OOM 与进程被杀

真实 `OutOfMemoryError` 先辨别发生在加载、预填充、解码还是并发请求分配阶段。用 `mthreads-gmi` 的进程占用和失败前已有分配统计区分自身容量、别的进程或缓存；进程 exit 137 另看有权限的 cgroup `memory.events` 与内核日志，单独判断是否被宿主或容器内存限制杀死。参考 `musa-oom-first-aid` 缩小复现。显存不足与 `status: 3` / `no device` 的定位路径见 [设备访问](driver-and-devices.md#容器无法枚举或初始化)。不终止其他用户进程。

## SGLang 已健康但请求失败

`GET /health` 返回 200，真实请求仍超时或输出退化时，先读启动日志里的 model、dtype、backend、设备与报错请求时间。用相同 tokenizer、最短有效输入和固定采样设置对比一次业务请求。已有结果可离线检查，请求产生推理前须授权。失败时区分模型或后端初始化、显存预算及 KV cache、请求格式、实际采样结果。单变量缩减上下文、并发或批大小只作为获授权后的实验。别用健康端点、端口连通或静默 CPU fallback 作为 GPU 成功证据。

## Transformers 远程模型代码加载失败

在使用 `trust_remote_code=True` 的老模型仓中，新版 `transformers` 可能依次暴露不同层的兼容问题。用故障入口的解释器记录 `transformers` 包版本和解析路径。对照已缓存模型的准确 revision、`config.json`（尤其是 `auto_map` 和 `is_decoder`）及自定义模块的导入和调用位置。

| 首错 | 核对位置 |
|---|---|
| `transformers.onnx` 缺失、`find_pruneable_heads_and_indices` 导入失败 | 比较模型导入表与当前包导出的入口，核对模型声明或历史跑通的版本。 |
| `is_decoder` 属性缺失、找不到 `get_head_mask` | 核自定义 config、模型基类与调用方的契约，包括属性默认值和 mask 形状。 |
| `meta tensor` 无法复制或迁移 | 查失败对象是参数还是 buffer，以及 device map 和低内存加载路径。若当前版本和设备放置支持且主存充足，可在隔离环境用 `low_cpu_mem_usage=False` 对照。仍失败时检查 checkpoint 是否覆盖相关参数、非持久 buffer 是否正确初始化。 |

有已知兼容组合时优先隔离锁定版本。必须保留新版时，基于同一 revision 和整张差异表集中评估垫片，分别核对 import、config 构造、权重与 buffer 加载、固定输入的最小输出。先核对缓存源码再决定是否运行自定义代码。

- [未验证] 出处为 Troubleshoot Wave 2 场景任务书的报错链。历史 KB《transformers5会把远程代码的非持久缓冲留成垃圾值》还记录过低内存开关对未初始化 buffer 无效的案例，本轮未复测。

## SGLang 图捕获与重编译上限

`FailOnRecompileLimitHit: recompile_limit reached with fullgraph=True` 表示重编译次数达到上限。用首个堆栈和实际生效的启动参数定位是 prefill、decode 还是请求触发的编译，再查分段图设置、输入或 batch 形状变化及 guard 失败。若能复现，按当前构建的帮助确认限制捕获尺寸或关闭对应图路径的选项，固定一个 shape 做单变量对照。记录开关和实际生效的后端。

首轮可用 30 秒读取现有启动日志，长阶段隔 30–60 秒比较一次进度，启动上限沿用任务约定。加载阶段看已加载的分片计数，图捕获阶段看完成的 shape 或批大小，首个请求按同一请求 ID 分别记提交、首包与完成。仍在递增的计数和首个明确报错分别记录。

- [未验证] 报错和 S5000 排查方向来自 Troubleshoot Wave 2 场景任务书。阶段区分参考历史 KB《SGLang首启要分别核对decode与prefill图配置并等待ready》，采样间隔为排查参考。

## SGLang 异常退出后仍占卡

服务被 `SIGKILL` 后，现场可能留下 GPU 进程表中的 `sglang::detokenizer`（任务书记录约 `41 MiB`）和 `PPID=1` 下的 `multiprocessing.resource_tracker`。先将设备进程表和对应 PID namespace 的 `ps` 对齐，按 PID、启动时间、UID、命令行和原任务进程组分别确认归属。用设备进程表判断谁持有显存，`PPID=1` 只说明进程已被接管。

按任务权限逐个核销身份已确认的残留。随后分别复查两个进程及目标 UUID 的 `mthreads-gmi` 进程表和显存，与启动前的卡态比对。归属不清的进程保留 PID 和观测交给维护方。

- [未验证] 出处为 Troubleshoot Wave 2 场景任务书记录的异常退出指纹。本轮未制造退出或终止进程。
