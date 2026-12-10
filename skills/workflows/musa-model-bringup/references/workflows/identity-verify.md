# 模型身份与权重下载

用户提供权重绝对路径时，按 [目标 MUSA 主机路径查验](preflight-probe.md#绑定-runner-的路径查验) 在目标 MUSA 主机查原路径。出处为 2026-11-29 MTT S5000 路径探针。

## 缓存与下载选项
- **本地复用**：可查 `$MODEL_CACHE_DIR/<org>/<model>`、`$HF_HOME` 或 `~/.cache/modelscope/hub/models/<org>/<model>`。共享只读盘可用 `timeout 5` 查精确子目录，根目录全量 `ls -la` 或 `find` 可能卡在 `lstat`。
- **国内镜像（`mirror_download.py` 单流断点续传 / `ModelScope` / `hf-mirror`）**：
   - 样张图片/音频建议直接在远端通过 `curl -fsSL` 从 `https://hf-mirror.com/...` 拉取，减少多轮分段传本地大图；
  - 大于 1 GB 的权重可用 [scripts/mirror_download.py](../../scripts/mirror_download.py) 或单流 `curl -fSL -sS -C - --connect-timeout 15 --speed-time 20 --speed-limit 65536` 顺序逐分片拉取。脚本默认先 ModelScope 再 `hf-mirror`。用 `modelscope.snapshot_download` / `huggingface_hub.snapshot_download` 时，`max_workers=2` 可缓解代理集体读超时。
   - 走 `hf-mirror` 时建议配齐：
     ```sh
     export HF_ENDPOINT=https://hf-mirror.com
     export HF_HUB_DISABLE_XET=1
     export HF_HUB_ENABLE_HF_TRANSFER=0
     ```
   - 用 `huggingface-cli download`、`huggingface_hub.snapshot_download` 或支持断点续传的 `curl -fsSL --retry 3 -C -` 拉取（外部下载建议使用 `https://`，防止仅配了 `HTTPS_PROXY` 的环境对明文 `http://` 报 DNS 解析失败）；若 Hub 仍因中间件异常报错，可直接 `curl` 从 `$HF_ENDPOINT/<repo>/resolve/main/` 逐文件拉取到本地目录再加载。
- **其他来源**：`hf-mirror` 失败或缺仓时可用 `modelscope download` 搜索或下载同名模型。可达时可用官方直连。PyPI 较慢时可试 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- **可选完整性核验**：可查 `config.json`、`.safetensors` 或 `.onnx` 文件大小，并使用发布方 SHA256 排查残缺权重。真实 Gated 需审批权重应如实报阻塞，不擅自替换不相关模型冒充原模型通过。
