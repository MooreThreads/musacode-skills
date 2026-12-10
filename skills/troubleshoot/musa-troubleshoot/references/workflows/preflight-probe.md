# 环境预检

运行环境、设备映射或包来源待核对时，可选用相关探针。已有日志或截图可参照[截图问诊](screenshot-triage.md)判读。

## 宿主、容器与设备

以下命令可在相关宿主或容器按需运行。列卡、节点元数据与实际设备计算是不同证据。

```sh
uname -mr
id
mthreads-gmi -L
mthreads-gmi
ls -l /dev/mtgpu* /dev/dri/renderD*
printf 'MTHREADS_VISIBLE_DEVICES=%s\nMUSA_VISIBLE_DEVICES=%s\n' \
  "${MTHREADS_VISIBLE_DEVICES-<unset>}" "${MUSA_VISIBLE_DEVICES-<unset>}"
```

- 宿主不列卡时，PCI 枚举和内核驱动可区分硬件发现与驱动故障。宿主日志及容器节点、组、ACL、cgroup 和注入库的差异见[机器排查](host-diagnostics.md)。
- 容器创建设备集合与进程逻辑 ordinal 是两层映射。`musa:0` 可能映射到不同的宿主 ordinal，同一 UUID 或 PCI bus 可关联宿主目标和容器分配。进程选型可在授权后查枚举、卡数、目标节点与列卡结果。无法确认映射时暂停计算。
- `musa-environment-check` 提供环境判读。设备初始化或分配显存取决于 GPU 执行授权。

## Python 解析与 ELF

用 `command -v python3` 核对解释器来源。下例用 `importlib.metadata` 和 `importlib.util.find_spec` 读取包元数据及解析路径，避免混导重型引擎。

```sh
# 可复用失败入口的解释器与工作目录。按需替换顶层模块名。
"$PYTHON" -B scripts/python-origin-probe.py torch torch_musa onnxruntime
```

- A（原环境）、B（`-s`）、C（`-s` 加去掉 `PYTHONPATH`）分别采样。A/B 变化指向 user site，B/C 变化指向环境路径。三者一致时仍可能有当前目录、站点钩子或入口修改 `sys.path` 的影响。实际入口的 `__file__` 日志可确认模块归属。
- `sh scripts/elf-deps.sh "$EXTENSION" "$CANDIDATE"` 静态读取报错扩展和候选库实体的大小、ELF 架构、`NEEDED` 与 `SONAME`。空壳、缺失、错误架构和 major 不同各有分支。搜索顺序和实际映射见[版本与 ABI](../faq/package-and-abi.md)。

## 出处与验证状态

- 本次 MTT S5000 覆盖 `mthreads-gmi -L`、单卡容器的只读模块解析、解释器与 SDK 实体的 ELF 检查和小张量设备执行。
- 历史实测经验记录了创建期设备暴露和进程选型的历史实测。
- 故障宿主、容器权限和跨代 soname 分支可配合共享库 `musa-environment-check` 按目标环境逐项核查。
- 任务级路径遮蔽已通过 [离线自测](../faq/README.md#离线自测-d3-04)。MTT S5000 使用现有环境解析，未注入遮蔽包。
