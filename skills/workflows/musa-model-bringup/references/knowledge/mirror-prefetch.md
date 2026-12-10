# 权重预取与断点续传

可复用任务给定的目录或本地缓存，见 [模型身份](../workflows/identity-verify.md)。加载报缺件时可查配置、tokenizer / processor 和权重索引，`*.index.json` 的 `weight_map` 提供分片清单。可选挂载可用 `timeout 5s stat -- "$OPTIONAL_MODEL_DIR"` 探测。

本地无快照时可用可写磁盘做单流预取。空间不足时可查磁盘余量，需检查下载来源时可选 `--dry-run`。命令中的 `REPO_ID` 为公开的 `OWNER/REPO`，`CACHE_DIR` 为本任务缓存根。

```bash
# 可选，查看下载计划：
python3 scripts/mirror_download.py --model "$REPO_ID" --out-dir "$CACHE_DIR" --dry-run

# 下载到缓存：
MODEL_DIR=$(timeout -k 10s 900s python3 scripts/mirror_download.py \
  --model "$REPO_ID" --out-dir "$CACHE_DIR" --file-timeout 180) || exit 1
printf '%s\n' "$MODEL_DIR"
```

- 默认试 ModelScope、hf-mirror，再以 `max_workers=2` 调用 Hugging Face Hub。使用 `--source modelscope` 或 `--source hf-mirror` 可限定来源。需要切到直连时，在网络可达的环境显式设 `HF_ENDPOINT=https://huggingface.co`，从全仓快照下载分支兜底。
- `--out-dir` 是缓存根。把命令打印的快照路径传给引擎。自带的 curl 下载分支逐个匹配清单条目，按来源与清单隔离续传文件。单次连接最多 15 秒，低速窗口 20 秒，每文件最多三次尝试，并受 `--file-timeout` 限制。源不支持 Range 时从头下载该文件。
- hf-mirror 的下载 URL 使用其 API 返回的 Git revision。清单提供字节数和 SHA256 时逐项校验。ModelScope 的默认分支可能移动。要求固定版本时可按指定 revision 获取快照，或用发布方 checksum 独立核验。下载排障可按需记录 revision、来源、条目长度和错误。
- 重试可复用同一缓存目录续传。Hub 镜像回退默认禁用 Xet 与 hf_transfer，避免并行通道绕开镜像。额外依赖可用 [隔离依赖](extra-deps-tiers.md)，本地快照和素材可直接供引擎加载。

## 出处和实测状态

- 这个版本的镜像预取脚本和默认预算只做了本地合成 Range 验证。接口依据为 [curl 手册](https://curl.se/docs/manpage.html)、[Hugging Face Hub 快照实现](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/_snapshot_download.py) 与本仓基线下载脚本。
- 2026-11-28 历史 S5000 冒烟报告的 `probe2_reachability`、`probe3a_download` 记录了公开镜像可达、校验和文件连接超时、wheel 可另行下载并做 SHA256 核对。
