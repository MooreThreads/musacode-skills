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
单卡非服务化 Hugging Face / PyTorch 离线推理任务。小模型单次离线运行或重排、分类冒烟优先用 `torch_musa`，需要交付 HTTP API 时走 `musa-sglang-lifecycle`（05-sglang-lifecycle）。

**[已实测]** 2026-11-29 MTT S5000 的已知结果矩阵乘与合成分类，各自从启动解释器到输出约 6.2 秒和 8.7 秒。实际权重、分词器和首次内核初始化都会影响冷启，几秒到十几秒仅作为轻量任务起步参考。出处与范围见 [单卡冒烟](references/engine-quickstart.md#出处和实测状态)。

## 标准流（Probe-First + 隔离依赖）
1. **确认基座与隔离依赖**：读取 [knowledge/extra-deps-tiers.md](references/extra-deps-tiers.md)；若模型需额外纯 Python 包（如 `timm`、`einops`、`librosa`），走独立 `venv` 或 `--target /tmp/mc_pydeps`，**绝对禁止修改基础 `torch`/`torch_musa`/`numpy`**。
2. **模型获取与代码审计**：已有权重先按 `musa-environment-check`（预探测） 检查原路径；需要下载时按 `musa-model-bringup`（身份核验） 获取指定 revision 的快照。若需 `trust_remote_code=True`，先完成下方兼容预检。
3. **加载报告审计（防静默丢权重与新版 API 差异）**：捕获 `from_pretrained` 加载输出；若出现 `MISSING` / `UNEXPECTED` 核心投影层或随机初始化头部，立即停机排查模型类是否错配（如 `transformers 5.x` 已移除 `AutoModelForVision2Seq`，多模态视觉理解应探测并改用 `AutoModelForImageTextToText`）。
4. **单卡真实上卡推理**：显式构造输入并将模型与张量移至 `musa:0`；若遇算子/Complex/SDPA/bf16 NaN 边界，先查 [knowledge/pitfalls-20.md](references/pitfalls.md) 切 `eager`/`sdpa` 或部分层 `fp32`（例如 MUSA `torch.bucketize` 暂不支持 `bf16` 时，可在进程内加最小包装将 `input`/`boundaries` 临时升至 `float32` 再还原）。
5. **输出质检与清理**：调用 `musa-model-bringup`（06-anti-fake-green） 验真并清理临时进程，确保显存恢复 `0 MiB`。

## 自定义模型代码的 Transformers 新版预检

**[未验证]** 适用于依赖 `trust_remote_code=True` 的仓，尤其是切换到 Transformers 5.x 时。出处为 [Transformers v5 迁移指南](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)、[模型加载文档](https://huggingface.co/docs/transformers/v5.0.0/en/models) 与 [v4 加载参数](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model#transformers.PreTrainedModel.from_pretrained)。

1. **首轮一次读齐配置与自定义代码。** 在目标 MUSA 主机 的已核验快照中，读取 `config.json` 的 `architectures`、`auto_map`、`num_labels` 和 `id2label`。按任务选 Auto 类。分类或重排还要核对分类头输出数与标签顺序，`num_labels` 未显式保存时核对加载后配置与权重头形状。沿 `auto_map` 找到自定义 `.py` 及其相对导入，检查全部 import（含多行 import）、下表的调用点、硬编码 CUDA 设备和 `flash_attn` 等依赖。同步记录目标解释器的 Transformers 版本，代码审阅完成后再开启 `trust_remote_code`。
2. **把兼容项合并成一份隔离改动。** 先判断能否在隔离环境固定到该模型已支持的版本；只有需要新版时才适配快照副本。根据调用语义处理下表识别出的全部项，保留原快照、基础环境和权重。

   | 首轮检查点 | 兼容处理 |
   |---|---|
   | `transformers.onnx` | 判断它是导出专用依赖还是推理必需。纯导出分支可把导入收进该分支，导出本身使用对应版本支持的入口。 |
   | `transformers.pytorch_utils.find_pruneable_heads_and_indices`、`get_head_mask` | 检查所有调用。需要真实剪枝或 head mask 时使用支持这些语义的版本；只在确认推理从不启用对应功能时隔离失效引用。 |
   | `config.is_decoder` 缺失 | 查模型配置类与注意力分支。确认编码器专用后才在隔离副本补 `False`；解码器保留原有配置语义。 |
   | 初始化或加载后残留 `meta` 张量 | 查构造器中读取张量值的调用，核对使用的版本是否实际支持 `low_cpu_mem_usage=False`。支持时可在内存够用的情况下以该参数且无 `device_map` 重试。5.x 可能忽略该旧参数，此时改用兼容初始化或固定支持的版本。转 MUSA 前检查没有残留 `meta` 参数或缓冲区。 |

3. **集中验证一次。** 把版本约束、适配与本地路径参数打包后再进入远端加载和推理。对照加载报告中的核心权重和任务头、一条真实输入的设备与输出形状。首轮已看到的问题一起处理，避免每个报错各做一次远端重启。
