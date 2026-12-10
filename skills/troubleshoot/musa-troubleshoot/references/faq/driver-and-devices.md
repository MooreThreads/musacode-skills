# 驱动和设备访问

## 用户权限

同一设备在桌面会话可用、无桌面的用户偶发 `MUSA error: initialization error` 时，可在失败用户会话执行 `id` 与 `ls -l /dev/mtgpu* /dev/dri/renderD*`，查看实际组/ACL 和节点是否存在。若确认为权限差异，由管理员授予本机策略要求的最小权限，例如节点归属的 render 或 video 组。重新登录后可用原用户复核。不要默认所有卡型都需同样的组，也不要用全局 chmod 或临时 root 充当修复。

## 容器无法枚举或初始化

`CreatePlatform failed`、分配器报 `status: 3`、`no device`（如某些版本的状态 100）指向初始化或枚举层，错误码以该版本头文件与原文为准。可查宿主列卡和出错容器的 `id`、`ls -l /dev/mtgpu* /dev/dri/renderD*`。宿主有权时可用 `docker inspect --format '{{.HostConfig.Runtime}} {{json .HostConfig.Devices}}' "$CONTAINER"` 核对容器配置。有节点仍可能被 cgroup 或 Unix 权限挡住，或发生 ELF/ABI 错误。经授权改用支持 MUSA 的 runtime 与最小设备授权，需要时可在独立容器复测。不要仅凭分配器文案缩小 batch 或无条件添加 `--privileged`。

## 卡号映射

`MTHREADS_VISIBLE_DEVICES` 主要用于容器创建时选设备，进程在已挂载的集合内用 `MUSA_VISIBLE_DEVICES` 调整逻辑视图。设置前者于已创建容器的 shell 不会改变设备挂载。可用宿主的 `mthreads-gmi -q` 与授权后目标进程的可见卡数及 UUID/PCI bus 核对映射。实际设备进程归属以探针 PID 与物理 UUID/PCI bus 对照为准，不能把逻辑 `musa:0` 当宿主 GPU0。需调整创建参数时先请用户确认目标卡及容器范围。可复用同一探针验证。

## mthreads-gmi 查询与 UUID

用故障环境里的 `mthreads-gmi -v` 和 `mthreads-gmi --help` 核对实际 CLI。若 `--query-gpu` 报 `Error: input is unknow`，在 2.3.3 上改用 `mthreads-gmi -q -i 0`（`0` 替换成已核对的 gmi 序号，可按帮助加 `--json`）。依赖 2.4.0 的查询脚本迁到旧底座时，先查选项和输出字段。

`-L` 的实测行形如 `GPU 0 : MTT S5000 (UUID : <uuid>)`，冒号两侧有空格，UUID 无 `GPU-` 前缀。下面的只读片段逐行输出「枚举序号 UUID」，接受冒号周围的空白并保留 UUID 原样。命令失败或设备行无法解析时保留非零状态。

```sh
gmi_list=$(mthreads-gmi -L) &&
    printf '%s\n' "$gmi_list" | awk '
        /^GPU[[:space:]]+[0-9]+[[:space:]]*:/ {
            if (!match($0, /\(UUID[[:space:]]*:[[:space:]]*[[:alnum:]-]+[[:space:]]*\)/)) {
                invalid = 1
                next
            }
            uuid = substr($0, RSTART, RLENGTH)
            sub(/^\(UUID[[:space:]]*:[[:space:]]*/, "", uuid)
            sub(/[[:space:]]*\)$/, "", uuid)
            split($0, fields, /[[:space:]:]+/)
            print fields[2], uuid
            found = 1
        }
        END { if (!found || invalid) exit 1 }
    '
```

- Troubleshoot S5000 的 `stage-probes.txt` 记录了 2.3.3 / Driver 3.3.8-server、`-L` 行和帮助中的 `-q`、`-i`、`--json`。
- 实测经验记录了 2.4.0 选项差异及旧版报错。解析片段仅做本地样例自测，未执行设备查询。

## 模块卸载显示 in use

`Module mtgpu is in use` 且 `lsmod | awk '$1=="mtgpu"'` 显示完整模块有引用，可查节点占用（`fuser -v /dev/mtgpu* /dev/dri/renderD*`，权限不足则交维护者）、依赖模块与服务。0% 利用率不能排除持有设备。计划停机重启时按该版本安装说明确认是否需要手工卸载；无需卸载时避免热切换。热变更由维护者在排空用户业务、核实运行容器实际状态与回滚方案后处理。禁止杀无关进程或强卸模块。

## 只有 mtgpu_tiny

`mthreads-gmi: failed to load driver` 且 `lsmod | grep -E 'mtgpu|sgpu'` 仅列轻量模块时，可对照 `lspci -D -d 1ed5:`、驱动包和模块加载策略（如 `grep -rEn '^[[:space:]]*(blacklist|install)[[:space:]]+mtgpu([[:space:]]|$)' /etc/modprobe.d`）、集群 mode 及受管 GPU 工作负载。托管环境宿主列卡失败可能不影响分配后的 pod；由平台确认。若准备转裸机，需先确认节点所有者、退出集群流程和回滚，禁止自行关调度服务或改黑名单。实体 PCI、模块或真实计算可用于验证裸机修复。

## 算力正常但解码失败

`mtjpegDecode failed with status 6`、`jpeg dec open failed -22` 加 `VPU_InitWithFW` 或 `JPU_Init` 指向解码链。对应时间段的 `journalctl -k -b --no-pager`（有权时）、驱动挂载、实际目标卡和固件有助于判读。计算正常、`vainfo` 能列能力都无法证明真解码成功。需验证实际解码时，获授权后只在选定卡上试一个本地小 JPEG。可用同输入 CPU 解码区分输入与设备问题。驱动切换、设备缺失、固件或 VA/DRM 库加载可按日志区分。维修或重启由维护者处理。避免反复 reset 或卸驱动。

## 现场环境指纹

仅特定机器失败时，可用 `mthreads-gmi -q`、`uname -r` 和 `journalctl --list-boots` 比较环境。OS/架构、驱动/工具链、卡与固件、实际模块参数、镜像 digest、失败命令、用户权限及操作时间线可按症状选查。需要核对时间线时，可用授权范围内的故障窗口，INFO 行也可能包含线索；报告摘录要脱敏。若怀疑 PCIe 链路，在已知设备 sysfs 下核对当前 link speed/width，别用开机时枚举信息替代。权限或日志轮转导致的缺口标明。

## 驱动升级后 gmi 失败

正在运行的内核 `uname -r`、已加载的 `mtgpu`、磁盘模块 `modinfo mtgpu`、驱动包状态和 `command -v mthreads-gmi` 指到的用户态工具可用于定位。已安装的软件包不能证明启动后已加载目标模块，工具的任意旧副本也可能与实际驱动不匹配。维护人员可结合内核头、引导、配套用户态包和可回退制品，经授权调整失配层。复核可选列卡、容器初始化或真实计算。
