---
name: musa-hf-small-model
description: |
  Load and run a public Hugging Face Transformers model on a single MUSA GPU, including offline snapshot loading.
  首次在 MUSA 上用 Transformers 运行公开的 Hugging Face 小模型时，验证权重加载和单卡前向。
  Triggers: "Hugging Face on MUSA", "transformers torch_musa", "运行 Hugging Face 小模型", "MUSA 跑 HF 模型"
metadata:
  version: "1.0.0"
  category: frameworks
  framework: pytorch
  hardware: ["MUSA", "MTT S5000", "MTT S4000"]
---

# 运行 Hugging Face 小模型

## 执行步骤

1. 在可运行 MUSA 张量计算的 Python 环境准备 `transformers` 和 `safetensors`。首次在线运行需要下载公开模型文件，MiniLM 权重约 91 MB。
2. 运行下列示例。它检查模型最后一层的 token 隐状态。

   ```python
   import torch
   import torch_musa
   from transformers import AutoModel, AutoTokenizer

   assert torch.musa.is_available(), "MUSA device unavailable"
   device = torch.device("musa:0")
   model_id = "sentence-transformers/all-MiniLM-L6-v2"
   tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
   model = AutoModel.from_pretrained(
       model_id, use_safetensors=True, trust_remote_code=False
   ).to(device).eval()
   inputs = tokenizer("Hello, MUSA!", return_tensors="pt").to(device)
   with torch.inference_mode():
       hidden = model(**inputs).last_hidden_state
   assert hidden.device == device
   assert tuple(hidden.shape) == (*inputs["input_ids"].shape, 384)
   assert torch.isfinite(hidden.cpu()).all().item()
   print(hidden.device, tuple(hidden.shape))
   ```

## 预期与排查

- 预期输出在 `musa:0`，形状为 `[1, 序列长度, 384]`。需要句向量时，按模型卡的池化与归一化说明继续。
- 离线使用时，在联网环境预先下载配置、分词器文件与权重，整体复制到运行环境。将 `model_id` 改为本地目录，例如 `"./minilm"`，并给两处 `from_pretrained` 都加上 `local_files_only=True`。

  ```bash
  hf download sentence-transformers/all-MiniLM-L6-v2 \
    config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors \
    --local-dir ./minilm
  ```

## 参考资料

- [MiniLM 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [公开权重文件](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/model.safetensors)
- [Transformers Auto 类](https://huggingface.co/docs/transformers/model_doc/auto)
- [Hugging Face 文件下载](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Transformers 离线模式](https://huggingface.co/docs/transformers/installation#offline-mode)
