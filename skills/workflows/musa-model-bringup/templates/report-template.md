# 模型拉起轻量交付报告模板（单文件严格 <= 512 KB）

- **模型 ID / 卡片**：`<HF/ModelScope ID>`
- **执行引擎与设备**：`<torch_musa / sglang / ort-musa>` | `musa:0`（驱动与 MUSA 版本来自实测探测）
- **来源与镜像路径**：`<本地复用 / hf-mirror / ModelScope>`
- **防假绿与精度校验结论**：
  - 设备真计算证明：`<显存峰值 MiB / providers[0] / 无 fallback 证明>`
  - 任务级有效性 / 双对照误差：`<top-1/margin/WER/RMS 或 PyTorch/ORT-CPU/ORT-MUSA 余弦与误差>`
  - 停服清场（若起服务）：`mthreads-gmi` 回 `0 MiB`
- **耗时统计**：`<加载 / Warmup / Steady-State 单次推理耗时>`
- **自有 S5000 三段式复现**：（按 `user-repro-3steps.md` 附独立最小脚本，禁止写死内部池路径或代理凭据）
