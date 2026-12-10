# 20 类粗粒度排障与防假绿速查手册

> 浓缩自千模实战经验与 ONNX Runtime MUSA 客户交付经验。按实际故障选用下表做法。

| 类号 | 故障类别 | 典型触发特征 | 通用处理方法 |
|---:|---|---|---|
| **01** | **隔离依赖与版本冲突** | `ImportError`、Tokenizer/Pipeline 属性缺失、NumPy 2.x ABI 冲突 | 使用独立 `venv` 或 `--target` + `PYTHONPATH` 注入隔离包，ABI 需要时可锁 `"numpy<2"`，不改基础 `torch`/`torch_musa` |
| **02** | **核心框架未识别新架构** | 报未知 `model_type` 或依赖已废弃旧 API | 不原地升级基础框架；确认能否在隔离栈装新版 `transformers`（继承底座 torch），否则诚实定性「框架待升级」 |
| **03** | **Remote-Code 与 API/Meta 断裂** | `trust_remote_code=True` 报错、meta tensor 未物化、权重初始化签名不兼容 | 检查 `auto_map` 与本地缓存逻辑，必要时做进程内局部兼容适配并记录补丁，不沉默吞错 |
| **04** | **设备映射不一致 / CUDA 硬编码** | 报 `cpu` vs `musa` mismatch，或零报错但 `mthreads-gmi` 无显存 | 将代码内硬编码 `.cuda` / `"cuda"` 参数化到 `musa:0`；检查中间激活与返回张量真实 `device` |
| **05** | **MUSA 算子/muDNN 边界与 SDPA** | `MmCall MUDNN failed`、Complex/Triton/FlexAttention 不支持 | 可用 `eager` / `sdpa` 纯 Torch 回退路径。精度有要求时可做数值或输出对比 |
| **06** | **半精度溢出与随机 NaN** | `bf16`/`fp16` 全 `NaN`/`Inf`、音视频破音或声码器相位漂移 | 对关键声码器、视觉编码器在进程内切回 `fp32` 并关闭激进 autocast |
| **07** | **Config 错配与静默丢权重假绿** | 加载不报错但打印 `UNEXPECTED`/`MISSING` 权重警告，输出乱码 | 加载报告可定位核心权重缺失，缺少 pooler 时可按模型文档切 CLS/均值池化。核心权重缺失如实报告 |
| **08** | **SGLang 原生缺口与回退崩溃** | 日志出现 `Falling back to Transformers` 后崩或返回空位 | 查配置架构名与原生支持，若回退失效且任务允许则切 PyTorch `torch_musa` 路径 |
| **09** | **SGLang Graph/KV 与停服残留** | CUDA Graph/Dynamo 重编译超限、退出后显存未释放 | 按显存切 `--disable-cuda-graph` / 调整 `--mem-fraction-static`；停服按记录 PID 终止本任务进程，参考样例/参考样例 验 `mthreads-gmi` 归 `0 MiB` |
| **10** | **对话模板、思考截断与多模态** | `/health` 200 但输出带思维控制标签、重排分失真或未看图 | 可查 chat template、reasoning parser 与视觉处理器加载状态，必要时可用无图或错图对照 |
| **11** | **下载阻塞、大文件超时、Xet 中断与挂载卡死** | `hf-mirror` 或多连接并发 `read timed out`、报 `cas-server.xethub`、`ls /data` 卡死 | >1GB 权重可用 `musa-model-bringup`（`scripts/mirror_download.py`）（单流 `curl -fSL -sS -C - --speed-time 20 --speed-limit 65536` 按 ModelScope → `hf-mirror` 拉取）。回退 `snapshot_download` 可用 `max_workers=2` 和 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`。只配 `HTTPS_PROXY` 时用 `https://`，`/data` 可用 `timeout 5`，卡死可绕到 `$WORK_DIR` 或 `/tmp` |
| **12** | **领域生态接口演化与底座版本陈旧** | `timm` 报 `Unknown model`、Diffusers/语音库参数签名更改 | 缺新模型定义时可用 `--target` 隔离装高版本包（如 `timm>=1.0.31 --no-deps`）不改底座 `torch` |
| **13** | **输入模板约定与特殊 Token 失配** | 把指令当正文朗读、padding 污染句向量或 mask 错误 | 可按原仓库配方检查提示符分隔（如指令结束符）与 padding mask 传递格式 |
| **14** | **任务判据设计与各向异性假绿** | 语义向量任意句余弦均 >0.9，或语音生成实为静音 | 可用同主题与跨领域句对查相似度余量，音频可查 RMS 与可懂语义，不把退化静音当通过 |
| **15** | **CPU 对照算力配额限流** | CPU 对照线程过多撞 cgroup 核限卡死或长生成超时 | 可按 cgroup 配额设 `torch.set_num_threads`，或只比前向 logits、减少生成 token |
| **16** | **单机多卡与通信（待多卡验证）** | 并行启动参数与实际可用卡数不符，或退出现无害 MCCL 日志 | 可按可用卡数定 TP，用 `mthreads-gmi` 区分显存残留与退出期噪声 |
| **17** | **Shell 差异、解码库与混合探测踩雷** | `/bin/sh` 报 `<(` 错、缺 `libjpeg`、单进程混导 `torch_musa`+重库触发 `SIGSEGV(-11)` | `/bin/sh` 下可改用 POSIX 语法，图片可经 `PIL.Image` 转内存，版本可用 `importlib.metadata` 或轻量子进程探测 |
| **18** | **引擎分类误读与支持表张冠李戴** | 混淆混合架构（如 Mamba2 vs Dense）行，误判不支持 | 可用 `config.json` 的 `architectures` 区分实际架构再查支持表 |
| **19** | **长尾预处理与离线适配器指向** | 首次加载远程代码长停顿、适配器模型找不到本地基座 | 可用加载超时与心跳观测，或在内存中把适配器基座指向已下载目录 |
| **20** | **ONNX Runtime MUSA 专坑** | 误装 CPU 版 ORT、连带升级 `numpy 2.x`、静默落 CPU、`sdpa` 导出含 `aten::index`、动态 Shape 节点触发 `disable_cpu_ep_fallback` 报错 | 可隔离安装 `V0.27.7`，遇 NumPy 遮蔽可移除本任务隔离目录里的 `numpy*`。导出可用 `attn_implementation="eager"`、`opset=17 dynamo=False`。需要零回退时可试 `disable_cpu_ep_fallback=1`，动态 Shape 等辅助节点拒载时可用 Profiling 核查 `MatMul/Conv` 等核心节点实际设备。显存可作辅助证据，TTS 相位异常可尝试关 TF32 |
