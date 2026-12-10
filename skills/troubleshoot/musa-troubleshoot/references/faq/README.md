# MUSA FAQ 检索索引

错误串、状态码、算子和搜索词均可用于检索。多条命中时可用「区分线索」选择相关分支。涉及写用户机器、依赖或 GPU 执行时，按 授权门执行。

| 可观察现象或搜索词 | 区分线索 | 条目 |
|---|---|---|
| `initialization error`，非 root 或无桌面时偶现 | 同设备，失败会话的有效用户组或 ACL 不同 | [用户权限](driver-and-devices.md#用户权限) |
| `libmusa.so: file too short`，容器内 | host 正常，容器实体为 0 字节或命中另一条软链 | [容器注入](libmusa.md#容器命中占位文件) |
| `CreatePlatform failed`、`MUSA memory allocation failed` 的 status 3 或 `no device` | 区分节点未暴露、用户/cgroup 无权限、初始化失败与真实 OOM | [设备枚举](driver-and-devices.md#容器无法枚举或初始化) |
| `mtjpegDecode` status 6、`jpeg dec open failed -22` | 核内核日志、VA/DRM、真实解码。计算正常不能替代 | [解码失败](driver-and-devices.md#算力正常但解码失败) |
| 只在某台机器失败、没有完整排查记录 | 同一命令与健康环境对照，检查固件、加载器、变更时间线 | [现场指纹](driver-and-devices.md#现场环境指纹) |
| `MTHREADS_VISIBLE_DEVICES` 未设置、设置后卡号仍不对，或 `invalid device ordinal` | 创建设备集合与 `MUSA_VISIBLE_DEVICES` 逻辑枚举用途不同 | [卡号映射](driver-and-devices.md#卡号映射) |
| `Module mtgpu is in use` | 有完整模块与非零引用 | [模块卸载](driver-and-devices.md#模块卸载显示-in-use) |
| `GetVersionString` 没有 commit、`git-commit-id=` 为空 | 分开引擎版本与制品来历 | [制品身份](package-and-abi.md#c-制品身份) |
| `RunBwdData`、`GEMM NOT_SUPPORTED` | 对照真正 ORT Run 状态、输出和算子位置 | [ConvTranspose](ort-runtime.md#convtranspose-gemm-日志) |
| `gpu-fw hang`、`Command Graph`、`invalid argument` | 固件复位与图重放失败时间相关，业务进度停滞 | [Graph 重放](ort-runtime.md#graph-重放失败) |
| `IOBinding` 绑定后更新不生效 | 输入跨内存域，更新后重绑改变输出 | [IOBinding](ort-runtime.md#iobinding-输入更新不生效) |
| `MUSA EP fallback to CPU`、`Falling back to ['CPUExecutionProvider']` | 保留首个加载错误、检查实际 session 和节点 placement | [静默回退](ort-runtime.md#静默-cpu-回退) |
| `libmusart.so.4` 找不到，仅有 `.so.5` | 检查 `DT_NEEDED`、真实库和 SDK major | [SDK soname](package-and-abi.md#sdk-soname) |
| `GLIBCXX_*`、`GLIBC_*` not found | import 已失败，核实际 libc 或 libstdc++ | [运行库符号](package-and-abi.md#c-和-c-运行库符号) |
| `Reduce silent zero`、归约全零但 Run 成功 | 输入非零，同设备上的同步单变量与 CPU 参照 | [归约全零](ort-runtime.md#reduce-静默全零) |
| 速度突然慢很多、`--target` / user site 多份包 | 检查真实解释器和模块路径 | [包遮蔽](package-and-abi.md#user-site-或-target-遮蔽) |
| 首次 `InferenceSession` 就 SIGSEGV | Python 包与 provider 路径是否同源 | [混装崩溃](package-and-abi.md#版本混装导致首个-session-崩溃) |
| `invalid resource handle`、`err 400` | 第一个可用，销毁后新 session 在同进程 Run 才失败 | [session 生命周期](ort-runtime.md#session-生命周期) |
| `CMake ... or higher is required`，离线构建失败 | 工具路径和传递依赖闭包 | [离线构建](package-and-abi.md#离线构建工具缺失) |
| `musa_utils.so: undefined symbol: muCtxSetCurrent` | 检查 helper 的 NEEDED 与真库符号 | [compile 加载](package-and-abi.md#编译扩展找不到-muctxsetcurrent) |
| 把宿主 SDK 挂进容器后出错 | 检查整树挂载覆盖 SDK、宿主注入是否独立 | [宿主 SDK 挂载](libmusa.md#挂载宿主-sdk) |
| `libmusa.so.1: file too short`，宿主也失败 | 真实驱动 ELF 截断、路径或包状态 | [宿主库截断](libmusa.md#宿主实体库截断) |
| `mthreads-gmi: failed to load driver`、只看到 `mtgpu_tiny` | 核实物理设备、模块策略及集群角色 | [轻量模块](driver-and-devices.md#只有-mtgpu_tiny) |
| 驱动升级后 gmi 失败 | 比较已加载 KMD、当前内核与 gmi 用户态工具 | [升级后列卡](driver-and-devices.md#驱动升级后-gmi-失败) |
| torch 张量 device 混用、SGLang 健康但推理异常、显存 `OutOfMemoryError` | 失败阶段、真实执行设备和资源边界可用于区分 | [框架速查](frameworks.md) |
| `Error: input is unknow`、`--query-gpu` 或 `(UUID : …)` | 核对 gmi 版本、查询选项和 UUID 格式 | [gmi 查询](driver-and-devices.md#mthreads-gmi-查询与-uuid) |
| `Unknown MUSA arch (mp_31)`、`multiple rules generate`、`opmath_type` | 区分架构参数、对象名碰撞与头文件 | [扩展编译](package-and-abi.md#musa-扩展编译报错) |
| `transformers.onnx`、`find_pruneable_heads_and_indices`、`is_decoder`、`meta tensor`、`get_head_mask` | 对照包版本、模型 config 和自定义模块 | [远程模型代码](frameworks.md#transformers-远程模型代码加载失败) |
| `FailOnRecompileLimitHit`、`fullgraph=True` | 用阶段日志区分加载、图捕获和请求编译 | [图捕获](frameworks.md#sglang-图捕获与重编译上限) |
| `SIGKILL` 后 `sglang::detokenizer`、`multiprocessing.resource_tracker` | 对照进程身份、PID namespace 和设备进程表 | [异常退出](frameworks.md#sglang-异常退出后仍占卡) |
| `pipefail`、`PIPESTATUS`、`printf: Illegal option`、只在本地查不到路径 | 核对目标 shell 与发生错误的文件系统层 | [Shell 与路径](../runtime-evidence.md#远端-shell-与路径自查) |

新增索引的出处与 / 状态见对应条目。

可在仓根执行 `rg -in --fixed-strings -- 'invalid resource handle' references/faq/`。替换为可见错误串，保留具体状态码与首个报错。
