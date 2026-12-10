# 迁移前预检

设备、源码路径、依赖或结果存疑时，可按问题选用探针。

## 目标 MUSA 主机与绝对路径

Relay 的远程命令使用会话分配或用户指定的目标 MUSA 主机。三条命令可按需独立使用。

```bash
mc""-exec ls
mc""-exec run "$runner" --timeout 20 -- mthreads-gmi
mc""-exec run "$runner" --cwd "$task_dir" --timeout 120 -- python3 verify.py
```

要核对用户给的绝对路径，可以在目标 MUSA 主机上原样探测。本地检查只反映本地环境。下面的写法保留空格等字面字符。

```bash
case "$abs_path" in /*) ;; *) exit 2 ;; esac
quoted_path=$(python3 -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$abs_path")
mc""-exec run "$runner" --timeout 15 -- "test -e $quoted_path"
```

可用 `test -d` 或 `test -r` 分辨类型与可读性。区分远端退出码和 Relay 错误。`test -e` 返回 1 时，父目录、挂载或传输位置也可能是原因。

绝对路径探针出处为 2026-11-29 MTT S5000 的 `verify-on-card.log`。在远端对含空格的绝对源码路径及缺件对照分别执行 `test -e`，得到预期退出状态。

## 设备、ABI 与依赖

- 列卡与框架执行各有独立证据，以目标进程所在容器为准。平台共享库 `musa-gpu-inspect` 和 `musa-environment-check` 有物理卡、逻辑序号及运行栈探针，`musa-first-tensor` 有小张量计算。纯 ONNX 可查 `musa-onnx-migration`。
- 扩展构建关注解释器与 Python ABI、框架实际导入位置、`mcc --version`、主机编译器、SDK 头文件和库的来源。导入异常见 [ELF 和 ABI 分诊](../knowledge/runtime-boundaries.md)。
- 可复用已有的源码、权重、依赖和缓存。缺件时，同一公开版本可从官方源、ModelScope 或 HF 镜像获取。下载不稳定或文件有疑问时，可按文件单流下载、设超时或校验哈希。纯 Python 包可用受信的清华 PyPI 镜像或用户批准的镜像。
- 底层 wheel 按 Python ABI、驱动、SDK 与架构选发行方配套版本。任务级 venv、获批的配套镜像和独立编译缓存可隔离新增依赖。怀疑基础 `torch`、`torch_musa` 或 NumPy 被遮蔽时，可查看实际 import 路径。
