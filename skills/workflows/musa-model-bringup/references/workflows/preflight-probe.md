# MUSA 宿主与容器环境探测

## 触发场景
环境信息不足或出现运行底座报错时，按需选探针。参考样例 交付与任务规范配方有关的环境差异。

## 可选探针
- **硬件与驱动**：`uname -m` 与 `mthreads-gmi` 可查看架构、卡数、型号、显存及驱动版本。不抢卡。
- **动态库**：遇 `file too short`，可用 `ls -lL /usr/lib64/libmusa* /usr/lib/x86_64-linux-gnu/libmusa* /usr/local/musa/lib/libmusa* 2>/dev/null` 检查 `libmusa.so` 是否为非零真实库，并定位挂载覆盖、stubs 或空占位。
- **解释器与引擎**：`sys.version` 和 `ensurepip` / `pip` 可用于定位 Python、装包或 ABI 问题。部分容器同进程混导 `torch_musa` 与 `sglang` / `timm` 可能触发 `SIGSEGV (rc=-11)`。版本探测可用 `importlib.metadata.version(...)` 或独立子进程。
- **联网失败**：可排查代理变量及 `https://hf-mirror.com`、`https://pypi.tuna.tsinghua.edu.cn/simple`、`https://docs.mthreads.com` 的可达性。遇 SSL 超时时可用 `curl --retry 3`。不使用硬编码内网地址。
- **共享盘探测**：共享只读模型根下劣化的子目录可能让 `ls -la` 或 `find` 卡在 `lstat`。可用 `timeout 5` 探测精确的 `<root>/<org>/<model>`，超时时可改用本地工作目录与 `scripts/mirror_download.py`。

## 目标 MUSA 主机的路径查验

- 用户明确给出的权重目录或输入绝对路径在目标 MUSA 主机上原样执行 `test -e "$abs_path"`。共享盘查验可用 `timeout -k 1s 5s test -e "$abs_path"` 区分存在、检查失败和超时。文件类型、可读性及快照完整性可按加载错误或配方需要查验。出处为 2026-11-29 MTT S5000 的带空格模型目录与输入文件探针。
- 本地沙箱的存在性结果只属于本地。目标 MUSA 主机没查到时核对绑定和挂载，保留用户原路径，不拼接 `$HOME` 或其他前缀。`library/models/` 任务规范正文的历史路径仅作来源参考。出处为 [04-card-reproduce](card-reproduce.md) 的资产取值规则。
