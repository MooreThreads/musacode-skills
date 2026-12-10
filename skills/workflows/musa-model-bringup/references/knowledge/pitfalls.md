# 20 类粗粒度排障与防假绿速查手册

> 浓缩自千模实战经验与 ONNX Runtime MUSA 客户交付经验。遇到异常时，先按触发特征定位类别，再采用 Probe-First 通用手段处理，严禁硬塞静态环境补丁。

| 类号 | 故障类别 | 典型触发特征 | 通用处理方法 |
|---:|---|---|---|
| **01** | **隔离依赖与版本冲突** | `ImportError`、Tokenizer/Pipeline 属性缺失、NumPy 2.x ABI 冲突 | 使用独立 `venv` 或 `--target` + `PYTHONPATH` 注入隔离包，锁 `"numpy<2"`，绝不改基础 `torch`/`torch_musa` |
| **02** | **核心框架未识别新架构** | 报未知 `model_type` 或依赖已废弃旧 API | 严禁原地升级基础框架；确认能否在隔离栈装新版 `transformers`（继承底座 torch），否则诚实定性「框架待升级」 |
| **03** | **Remote-Code 与 API/Meta 断裂** | `trust_remote_code=True` 报错、meta tensor 未物化、权重初始化签名不兼容 | 检查 `auto_map` 与本地缓存逻辑，必要时做进程内局部兼容适配并记录补丁，禁止沉默吞错 |
| **04** | **设备映射不一致 / CUDA 硬编码** | 报 `cpu` vs `musa` mismatch，或零报错但 `mthreads-gmi` 无显存 | 将代码内硬编码 `.cuda()` / `"cuda"` 参数化到 `musa:0`；检查中间激活与返回张量真实 `device` |
| **05** | **MUSA 算子/muDNN 边界与 SDPA** | `MmCall MUDNN failed`、Complex/Triton/FlexAttention 不支持 | 先探测可用后端并切至 `eager`/`sdpa` 纯 Torch 回退路径，随后执行数值/输出对比验真 |
| **06** | **半精度溢出与随机 NaN** | `bf16`/`fp16` 全 `NaN`/`Inf`、音视频破音或声码器相位漂移 | 对关键声码器、视觉编码器在进程内切回 `fp32` 并关闭激进 autocast |
| **07** | **Config 错配与静默丢权重假绿** | 加载不报错但打印 `UNEXPECTED`/`MISSING` 权重警告，输出乱码 | 强制审计加载报告；若缺少 pooler 则按文档切 CLS/均值池化，发现核心权重缺失直接判失败 |
| **08** | **SGLang 原生缺口与回退崩溃** | 日志出现 `Falling back to Transformers` 后崩或返回空位 | 查配置架构名与原生支持，若回退失效且任务允许则切 PyTorch `torch_musa` 路径 |
| **09** | **SGLang Graph/KV 与停服残留** | CUDA Graph/Dynamo 重编译超限、退出后显存未释放 | 按显存切 `--disable-cuda-graph` / 调整 `--mem-fraction-static`；停服按记录 PID 终止并验 `mthreads-gmi` 归 `0 MiB` |
| **10** | **对话模板、思考截断与多模态** | `/health` 200 但输出带思维控制标签、重排分失真或未看图 | 校验 chat template、reasoning parser 与视觉处理器加载状态；必须跑「无图/错图对照」 |
| **11** | **下载阻塞、大文件超时、Xet 中断与挂载卡死** | `hf-mirror` 或多连接并发 `read timed out`、报 `cas-server.xethub`、`ls /data` 卡死 | **>1GB 大模型优先调用 `demos/mirror_download.py`（顺序单流 `curl -fSL -sS -C - --speed-time 20 --speed-limit 65536` 拉 ModelScope → `hf-mirror`）**；若退回 `snapshot_download` 限 `max_workers=2` 并设 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`；外链仅 `https://`；`/data` 用 `timeout 5` 探测，卡死即绕走 `/work` 或 `/tmp` |
| **12** | **领域生态接口演化与底座版本陈旧** | `timm` 报 `Unknown model`、Diffusers/语音库参数签名更改 | 核实本地库版本与模型要求差异，缺新模型定义时用 `--target` 隔离装高版本包（如 `timm>=1.0.31 --no-deps`）不改底座 `torch` |
| **13** | **输入模板约定与特殊 Token 失配** | 把指令当正文朗读、padding 污染句向量或 mask 错误 | 严格核对原仓库提示符分隔（如指令结束符）与 padding mask 传递格式 |
| **14** | **任务判据设计与各向异性假绿** | 语义向量任意句余弦均 >0.9，或语音生成实为静音 | 使用同主题 vs 跨领域句对测差值余量；音频必须验非零 RMS 能量与 ASR/可懂度校验 |
| **15** | **CPU 对照算力配额限流** | CPU 对照线程过多撞 cgroup 核限卡死或长生成超时 | 探测真实 cgroup 配额设 `torch.set_num_threads`；大模型 CPU 对照只比前向 logits 或限少 token |
| **16** | **单机多卡与通信（待多卡验证）** | 并行启动参数与实际可用卡数不符，或退出现无害 MCCL 日志 | 先探测可用卡数定 TP；停服结果以显存回到 `0 MiB` 为准，避免被退出期噪声误导 |
| **17** | **Shell 差异、解码库与混合探测踩雷** | `/bin/sh` 报 `<(` 错、缺 `libjpeg`、单进程混导 `torch_musa`+重库触发 `SIGSEGV(-11)` | Shell 严守 POSIX `sh`；图片经 `PIL.Image` 转内存；包版本探测用 `importlib.metadata` 或拆轻量子进程 |
| **18** | **引擎分类误读与支持表张冠李戴** | 混淆混合架构（如 Mamba2 vs Dense）行，误判不支持 | 先读 `config.json` `architectures`，区分底座类名后再套用先验支持表 |
| **19** | **长尾预处理与离线适配器指向** | 首次加载远程代码长停顿、适配器模型找不到本地基座 | 开加载超时与心跳观测；内存中修改适配器基座指向已下载目录 |
| **20** | **ONNX Runtime MUSA 专坑** | 误装 CPU 版 ORT、连带升级 `numpy 2.x`、静默落 CPU、`sdpa` 导出含 `aten::index`、动态 Shape 算子触发 `disable_cpu_ep_fallback` 报错 | 隔离装 `V0.27.7`+删目标目录 `numpy*`；导出加 `attn_implementation="eager"`、`opset=17 dynamo=False`；按两级防回退（先试 `disable_cpu_ep_fallback=1`，若仅辅助索引/Shape 在 CPU 则用 Profiling 逐节点确认 `MatMul/Conv` 全在 MUSA + 真显存）；TTS 关 TF32 |
