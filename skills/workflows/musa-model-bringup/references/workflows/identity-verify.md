# 技能 2：源码、环境与模型权重获取与身份核验（Mirror-First + Identity）

**[已实测]** 用户提供权重绝对路径时，先按 [本地路径查验](preflight-probe.md#绑定-runner-的路径查验) 在目标 MUSA 主机 查原路径。用户未提供路径时再走下面的缓存和镜像顺序。

## 下载铁律：本地已有 → 国内镜像优先 → 直连兜底（连不上官网绝不放弃）
1. **先探测本地已有权重**：按顺序探测本地可写目录（`/work/models/<org>/<model>`、`$HF_HOME`、`~/.cache/modelscope/hub/models/<org>/<model>`）与可选共享只读精确路径（`<root>/<org>/<model>`，必须用 `timeout 5` 包裹，超时即跳过）；**严禁对共享只读模型根目录整目录执行 `ls -la` 或 `find`**（单个劣化子目录会阻塞整层 `lstat`）。本地命中完整权重则直接复用，未命中再走镜像下载。
2. **国内镜像首选（`mirror_download.py` 单流断点续传 / `ModelScope` / `hf-mirror`）**：
   - 样张图片/音频直接在远端通过 `curl -fsSL` 从 `https://hf-mirror.com/...` 拉取，禁止多轮分段传本地大图；
   - 大于 1 GB 的大模型权重优先使用 [demos/mirror_download.py](../../scripts/mirror_download.py) 或单流 `curl -fSL -sS -C - --connect-timeout 15 --speed-time 20 --speed-limit 65536` 按顺序逐分片拉取（先 ModelScope 再 `hf-mirror`），避免多连接并发打满出网代理集体读超时；若退回 `modelscope.snapshot_download` / `huggingface_hub.snapshot_download`，限制 `max_workers=2`；
   - 走 `hf-mirror` 时必须设齐：
     ```sh
     export HF_ENDPOINT=https://hf-mirror.com
     export HF_HUB_DISABLE_XET=1
     export HF_HUB_ENABLE_HF_TRANSFER=0
     ```
   - 用 `huggingface-cli download`、`huggingface_hub.snapshot_download()` 或支持断点续传的 `curl -fsSL --retry 3 -C -` 拉取（外部下载统一使用 `https://`，防止仅配了 `HTTPS_PROXY` 的环境对明文 `http://` 报 DNS 解析失败）；若 Hub 仍因中间件异常报错，可直接 `curl` 从 `$HF_ENDPOINT/<repo>/resolve/main/` 逐文件拉取到本地目录再加载；**不要被卡死的可选只读挂载拖住**。
3. **ModelScope 与国内 PyPI 镜像回退**：
   - `hf-mirror` 失败、超时或缺少仓库时，立即尝试 **ModelScope**（`modelscope download` 或等价公开模型库 API）搜索/下载同名开源权重；
   - 安装额外纯 Python 依赖包时，若默认 PyPI 慢或超时，切 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 等国内 PyPI 镜像。
4. **直连兜底与身份校验**：最后可尝试官方直连；所有落盘权重必须校验 `config.json` 与 `.safetensors`/`.onnx` 文件大小及 SHA256，防 HTML 错页或残缺文件假绿；**必须明确区分真实 Gated 需审批权重** 并诚实报阻塞，不得擅自替换不相关模型。
