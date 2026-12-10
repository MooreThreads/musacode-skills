# 技能 1：宿主与容器 MUSA 运行底座探测与体检（Preflight & Runtime Gate）

## 触发场景
目标 MUSA 主机 的拉起任务开局（Step 0），用于确认卡型、驱动、Python 环境、动态库和输入资产。

## 核心步骤
1. **硬件与驱动探测**：运行 `uname -m` 与 `mthreads-gmi`，记录可用卡数、型号、总显存、空载显存及驱动版本。
2. **动态库硬链路核验（防 `file too short` 假挂载）**：检查常见库路径（如 `ls -lL /usr/lib64/libmusa* /usr/lib/x86_64-linux-gnu/libmusa* /usr/local/musa/lib/libmusa* 2>/dev/null`），核实 `libmusa.so` 为非 0 字节真实动态库而非 stubs 或空占位；排查是否为整目录覆写导致的失效。
3. **Python 与推理引擎探测**：探测默认 `python3` 及常用虚拟环境路径，打印 `sys.version`、`ensurepip`/`pip` 可用性；**注意**：实测在部分 MUSA 容器内同一进程同时导入多个重型 C++ 框架（如 `torch_musa` 与 `sglang`/`timm`）可能触发进程退出 `SIGSEGV (rc=-11)`，因此版本探测应优先使用轻量 `importlib.metadata.version(...)` 或分包独立子进程检查。
4. **网络与镜像出口探测**：在不使用硬编码内网地址的前提下，探测当前代理变量及 `https://hf-mirror.com`、`https://pypi.tuna.tsinghua.edu.cn/simple`、`https://docs.mthreads.com` 可达性（curl/requests 建议带 `--retry 3` 防偶发 SSL 超时）。
5. **共享只读存储安全探测**：严禁对共享只读模型根目录整目录执行 `ls -la` 或 `find`（单个劣化子目录会阻塞整层 `lstat`）；如需探测本地预置模型，只对精确的 `<root>/<org>/<model>` 子目录路径加 `timeout 5` 探测，一旦超时立即跳过并改用本地可写工作目录与 `demos/mirror_download.py`。

## 目标 MUSA 主机 的路径查验

- **[已实测]** 用户明确给出的权重目录或输入绝对路径在目标 MUSA 主机 上原样执行 `test -e "$abs_path"`。共享盘查验用 `timeout -k 1s 5s test -e "$abs_path"`，分别记录存在、检查失败或超时。通过后按用途验证目录或文件类型、可读性及快照完整性。出处为 2026-11-29 MTT S5000 的带空格模型目录与输入文件探针。
- **[未验证]** 本地沙箱的存在性结果只属于本地。目标 MUSA 主机 没查到时核对绑定和挂载，保留用户原路径，不拼接 `$HOME` 或其他前缀。`library/models/` 卡片正文的历史路径只供只读溯源，禁止探测或枚举。出处为 [04-card-reproduce](card-reproduce.md) 的资产取值规则。

## 输出规范
汇总成环境简报后再路由后续技能；禁止在探测完成前直接假设任何容器路径存在。
