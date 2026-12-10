---
name: musa-pytorch-bringup
description: |
  Bring up open-source PyTorch and Hugging Face models on a single MUSA GPU with isolated dependencies, Transformers v4/v5 compatibility checks, weight-loading audit, and real output verification.
  在单卡 MUSA 上开箱运行 PyTorch (`torch_musa`) 开源模型，覆盖隔离依赖安装、权重加载报告审计、Transformers 新版兼容预检与真实推理验真。
  Triggers: "PyTorch MUSA bringup", "torch_musa model bringup", "Transformers on MUSA", "PyTorch 模型拉起", "torch_musa 跑开源模型"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 技能 3：PyTorch (`torch_musa`) 单卡开源模型开箱

## 适用场景
视觉推理（跑通一个 HF 模型）及 多模态推理 中的非服务化单卡推理任务。小模型单次离线运行、重排和分类可使用 `torch_musa`。HTTP API 任务见 `musa-sglang-lifecycle`。

2026-11-29 MTT S5000 的已知结果矩阵乘与合成分类，各自从启动解释器到输出约 6.2 秒和 8.7 秒。实际权重、分词器和首次内核初始化都会影响冷启，几秒到十几秒仅作为轻量任务起步参考。出处与范围见 [单卡冒烟](references/engine-quickstart.md#出处和实测状态)。

## 单卡推理

- 模型需要额外依赖时可用 [隔离依赖](references/extra-deps-tiers.md)（`venv` 或 `--target /tmp/mc_pydeps`），**绝对禁止修改基础 `torch`/`torch_musa`/`numpy`**。模型路径及快照选项见 `预探测` 和 `身份核验`。
- 参考样例 用样例输入验证输出合理、张量确实位于 `musa:0`，交付显存、耗时和复现脚本。参考样例 按注入配方验证。按需采用 `输出校验参考`。
- `from_pretrained` 中核心投影层 `MISSING` / `UNEXPECTED` 或随机初始化头部可能是模型类错配。Transformers 5.x 已移除 `AutoModelForVision2Seq`，视觉理解可检查 `AutoModelForImageTextToText`。
- 算子、Complex、SDPA 或 bf16 NaN 问题见 [常见故障](references/pitfalls.md)。MUSA `torch.bucketize` 不支持 bf16 的路径可在进程内将 `input` / `boundaries` 临时升至 `float32` 再还原。

## 自定义模型代码的 Transformers 新版兼容参考

适用于依赖 `trust_remote_code=True` 的仓，尤其是切换到 Transformers 5.x 时。出处为 [Transformers v5 迁移指南](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)、[模型加载文档](https://huggingface.co/docs/transformers/v5.0.0/en/models) 与 [v4 加载参数](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model#transformers.PreTrainedModel.from_pretrained)。

出现版本或加载问题时，可从 `config.json` 的 `architectures`、`auto_map`、`num_labels` 和 `id2label` 定位 Auto 类、自定义模块、分类头和标签顺序。配置缺少 `num_labels` 时可查加载后的配置与权重头形状。可从相对导入核对硬编码 CUDA 设备、`flash_attn` 与下表所列 API。兼容版本可固定在隔离环境，需适配新版时可用快照副本。

| 触发点 | 兼容处理 |
|---|---|
| `transformers.onnx` | 判断它是导出专用依赖还是推理必需。纯导出分支可把导入收进该分支，导出本身使用对应版本支持的入口。 |
| `transformers.pytorch_utils.find_pruneable_heads_and_indices`、`get_head_mask` | 需要真实剪枝或 head mask 时使用支持这些语义的版本。在对应功能未启用的推理分支可隔离失效引用。 |
| `config.is_decoder` 缺失 | 查模型配置类与注意力分支。确认编码器专用后才在隔离副本补 `False`；解码器保留原有配置语义。 |
| 初始化或加载后残留 `meta` 张量 | 检查构造器中读取张量值的调用。兼容版本且内存可用时，可去掉 `device_map` 并尝试 `low_cpu_mem_usage=False`。5.x 可能忽略旧参数，可改用兼容初始化或固定支持的版本。残留 `meta` 参数或缓冲区无法直接转到 MUSA。 |
