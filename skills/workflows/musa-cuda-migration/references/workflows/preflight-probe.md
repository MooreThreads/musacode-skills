# 迁移前预检

1. 在目标入口实际使用的容器中按共享 `musa-gpu-inspect` 记录架构、驱动和可见卡，结合卡标识与框架逻辑序号核实目标。PyTorch 路径按 `musa-environment-check` 检查解释器和扩展，再经授权按 `musa-first-tensor` 做小张量计算。纯 ONNX 路径按 `musa-onnx-migration`（ONNX 迁移） 检查 provider 并跑最小 session。
2. 记录解释器路径、Python ABI、框架版本及实际导入位置。需要 native 构建时量测 `mcc --version`、主机编译器、构建器和 SDK 头文件/库的实际来源。仅在错误指向库加载时检查目标文件与软链、ELF 架构和依赖解析，区分容器设备注入、用户态 ABI 与源代码错误。
3. 在用户批准的工作目录登记上游提交或脚本哈希、依赖清单、入口、固定输入、权重和参考产物。明确路径归属是调用方本地还是会话目标 MUSA 主机。用户给出绝对源码或扩展路径时，先在**目标 MUSA 主机**按原字面执行 `test -e "$abs_path"`，必要时再查 `test -d` 或 `test -r`。绝对路径禁止拼接 `$HOME`。本地沙箱的检查结果只适用于本地。

   ```bash
   case "$abs_path" in /*) ;; *) exit 2 ;; esac
   quoted_path=$(python3 -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$abs_path")
   bash run "$runner" --timeout 15 -- "test -e $quoted_path"
   ```

   同时核对命令退出码与 Relay 错误。远端命令返回 1 时，记录原路径和目标 MUSA 主机，核对父目录是否可达，再确认挂载或传输位置。完成这一步之前禁止按缺件从零重写已有扩展；证实缺件后按入口的镜像顺序补齐经授权的资产。
4. 环境缺件时优先复用配套安装，或使用任务级 venv、已批准的配套镜像及独立编译缓存。安装前后核对依赖和实际 import，避免隔离环境意外遮蔽基础框架。目标卡不可执行或依赖缺少合法来源时保留首个错误和所需补给。

[已实测] 绝对路径探针出处为 2026-11-29 MTT S5000 的 `verify-on-card.log`。在远端对含空格的绝对源码路径及缺件对照分别执行 `test -e`，得到预期退出状态。
