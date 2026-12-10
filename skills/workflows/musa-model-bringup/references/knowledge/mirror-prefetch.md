# 权重预取与断点续传

先按 [身份核验](../workflows/identity-verify.md) 检查任务给定的本地模型目录，以及已探测到的缓存。验证配置、模型所需的 tokenizer/processor 和权重索引。若有 `*.index.json`，按 `weight_map` 去重后逐一检查全部分片。记录 revision、文件长度及可用的发布校验和。可选挂载只做有时限的探测，例如 `timeout 5s stat -- "$OPTIONAL_MODEL_DIR"`。

本地快照缺失时，用可写磁盘做单流预取。先查可用空间。将 `REPO_ID` 设为公开的 `OWNER/REPO`，`CACHE_DIR` 设为该实例专用缓存目录。

```bash
python3 demos/mirror_download.py --model "$REPO_ID" --out-dir "$CACHE_DIR" --dry-run
MODEL_DIR=$(timeout -k 10s 900s python3 demos/mirror_download.py \
  --model "$REPO_ID" --out-dir "$CACHE_DIR" --file-timeout 180) || exit 1
printf '%s\n' "$MODEL_DIR"
```

- 默认试 ModelScope、hf-mirror，再以 `max_workers=2` 调用 Hugging Face Hub。使用 `--source modelscope` 或 `--source hf-mirror` 可限定来源。需要切到直连时，在网络可达的环境显式设 `HF_ENDPOINT=https://huggingface.co`，从全仓快照下载分支兜底。
- `--out-dir` 是缓存根。把命令打印的快照路径传给引擎。自带的 curl 下载分支逐个匹配清单条目，按来源与清单隔离续传文件。单次连接最多 15 秒，低速窗口 20 秒，每文件最多三次尝试，并受 `--file-timeout` 限制。源不支持 Range 时从头下载该文件。
- hf-mirror 的下载 URL 使用其 API 返回的 Git revision。清单提供字节数和 SHA256 时逐项校验。ModelScope 的默认分支可能移动。要求固定版本时使用明确 revision 的上游快照或发布方 checksum 清单，并在加载前独立核验。只有长度的条目按长度核查，缺少校验元数据时保留来源与版本证据。
- 失败时保存首个下载异常和来源。重试使用同一缓存目录，避免清除中断的下载。已有已核验快照可直接传给引擎的本地目录参数。Hub 镜像回退默认禁用 Xet 与 hf_transfer，避免并行通道绕开镜像。纯 Python 依赖在隔离环境准备，起服阶段只用本地模型和本地素材。

## 出处和实测状态

- **[未验证]** 这个版本的镜像预取脚本和默认预算只做了本地合成 Range 验证。接口依据为 [curl 手册](https://curl.se/docs/manpage.html)、[Hugging Face Hub 快照实现](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/_snapshot_download.py) 与本仓基线下载脚本。
- **[已实测]** 2026-11-28 历史 S5000 冒烟报告的 `probe2_reachability`、`probe3a_download` 记录了公开镜像可达、校验和文件连接超时、wheel 可另行下载并做 SHA256 核对。两次 HTTP 结果应按对象记录。
