# 验证负载

在已有相应 MUSA 运行时的用户单卡环境执行。脚本各自跑一臂，参数见 `--help`。[验证说明](README.md)包含合成负载的验收口径。

- **Torch** · `torch_inference.py` 生成固定权重和两组固定张量，含 attention、MLP、层间同步和主机预处理负载。需要可用的 torch_musa。编译选项依赖当前后端，存疑时可探测。每次输出首次与稳态墙钟、每样本最低 cosine、最大绝对误差和 A→B→A 检查。
- **ORT** · `ort_inference.py` 用 NumPy 与 ONNX 生成小图，在同一 ORT-MUSA wheel 上做 CPU 参考和 MUSA 对照。IOBinding/Graph 依赖 wheel 支持设备 OrtValue、地址稳定缓冲和捕获。Host 与 binding 形态均含真实 H2D/D2H。需要图和分派日志时，可创建 `out/` 并用 `--diagnostic --optimized-out out/arm.onnx`，诊断开销可用独立进程隔离。
- **SGLang ** · `sglang_load.py` 通过直连回环端口的原生 `/generate` 客户端发送固定文本，以第一个含 token 的事件计算 TTFT。首帧合并多个 token 时，按首帧后的 token 数计算 TPOT。单帧即完整输出时 TPOT 不适用。可用 `--mode timing --quality-out out/arm.quality.json` 在本臂计时后、停服前保存 token、文本和结束原因，计时 JSON 仍通过 stdout 输出。需要短答案检查时，可加 `--semantic-probes PATH` 在同一窗口检查 1–2 条短答案。独立 `--mode quality` 也可在已存活的臂上运行。出处见 `musa-sglang-tuning`。
- Torch / ORT 可用 `--observe-s 5` 在计时结束后短暂停留，便于读取活动显存。任务规范要求清理证据时可在退出后读取目标卡显存。退出码和外部读数也可用于验证。

- **固定语料批扫描** · `batch_sweep.py` 用同一 FP32 语料验证 Torch batch 的 Host 与常驻两种口径，另提供 ORT-MUSA 的 Host 路径。命令见 `musa-batch-capacity`。
- **服务与发压进程管理 ** · `run_local_service.py` 在无代理环境的独立进程组启动前台服务与客户端，默认等待本地健康检查 360 秒，并在退出时回收。配置 `--load-timeout` 时包含质量窗口。跨并发对比可用 `sglang_load.py --warmup-requests` 固定预热请求数。出处与用法见 `musa-sglang-tuning` 和 `musa-batch-capacity`。
