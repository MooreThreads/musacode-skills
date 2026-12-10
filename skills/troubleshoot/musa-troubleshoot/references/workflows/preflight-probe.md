# 排查前置

1. 在用户授权范围内确认失败命令运行位置、镜像标识、执行用户和对应解释器。宿主机与容器各自采集并标注。无 目标 MUSA 主机 时使用[截图问诊](screenshot-triage.md)。
2. 先看 `uname -m`、`uname -r`、`mthreads-gmi`、`id` 和 `ls -l /dev/mtgpu* /dev/dri/renderD*`。探测命令不存在或权限受限时写明，保留同一环境的错误原文。借助 `musa-environment-check` 判读。该共享技能中会初始化设备或实际分配显存的步骤留待授权后。
3. 检查包元信息及解析路径。先用 `python3 -B` 读取 `importlib.metadata` 和 `importlib.util.find_spec`，避免把多套重型引擎导入同一进程。确认 `command -v python3` 指到原运行环境；`find_spec` 只是解析证据。
4. 容器创建时的设备集合和进程内逻辑 ordinal 分开核对。仅确认与本次相关的 UUID 或 PCI bus 和可见卡数，`musa:0` 可能映射到不同的宿主 ordinal。
5. 若已获准复现且确需依赖，按 入口 的镜像优先原则。仅访问用户指定缓存或公开制品。探测封顶，单流重试。写目标与变更范围以用户授权为准。

## 首轮命令

在失败的宿主或容器里分别执行前两段，标注执行位置。变量使用失败入口的值。

```sh
uname -mr
id
mthreads-gmi -L
mthreads-gmi
ls -l /dev/mtgpu* /dev/dri/renderD*
printf 'MTHREADS_VISIBLE_DEVICES=%s\nMUSA_VISIBLE_DEVICES=%s\n' \
  "${MTHREADS_VISIBLE_DEVICES-<unset>}" "${MUSA_VISIBLE_DEVICES-<unset>}"
```

```sh
# 用失败入口的解释器，从相同工作目录执行。按需替换顶层模块名。
"$PYTHON" -B samples/python-origin-probe.py torch torch_musa onnxruntime
```

- 宿主不列卡时，先记录 PCI 枚举和内核驱动。权限允许时沿[机器排查](host-diagnostics.md)读取故障窗口日志。只有容器信息时，宿主状态留作未知。
- 宿主列卡、容器缺目标设备节点时，查创建期 runtime 和设备分配。节点存在但失败用户无法初始化时，查组、ACL、设备 cgroup 与注入库。用失败用户复验。创建设备集合与进程逻辑可见集合分别核对。
- 卡号有歧义时，用同一 PCI bus 或 UUID 核对宿主目标与容器分配。获准初始化后再核进程枚举。单卡 目标 MUSA 主机 记录唯一设备节点、列卡结果和运行时可见数。无法建立唯一对应时暂停计算。
- 解析结果按 A（原环境）→ B（`-s`）→ C（`-s` 加去掉 `PYTHONPATH`）判读。A/B 变化指向 user site 启动链，B/C 变化指向环境路径。结果一致时，仍要查当前目录、站点启动钩子或入口是否修改了 `sys.path`。用实际入口的已有 `__file__` 日志确认模块，原生加载路径另核。路径对外只保留足以区分来源的片段。
- 对附件中的库先做静态检查。`sh samples/elf-deps.sh "$EXTENSION" "$CANDIDATE"` 的参数是报错扩展和要核对的候选库实体。检查大小、ELF 架构及 `NEEDED` 与 `SONAME`。空壳、文件缺失、错误架构和 major 不同走各自分支。ELF 可读后仍需验证进程搜索顺序和实际映射。详见[版本与 ABI](../faq/package-and-abi.md)。

## 出处与验证状态

- [已实测] MTT S5000 覆盖 `mthreads-gmi -L`、单卡容器的只读模块解析、解释器与 SDK 实体的 ELF 检查和小张量设备执行。
- [已实测] KB《MUSA 容器可见卡与计算落点要分别核验》记录了创建期设备暴露和进程选卡的历史实测。
- [未验证] 故障宿主、容器权限和跨代 soname 分支依据《06 通用排查》技能 1–2、KB《libmusart 能不能看见都不算数》和共享库 `musa-environment-check`。本次 Stage 未注入这些条件。
- [未验证] 任务级路径遮蔽已通过 离线自测。Stage 使用现有环境解析，未注入遮蔽包。
