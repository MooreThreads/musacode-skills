---
source: MUSA 驱动库症状手册与容器注入诊断@2.3
---

# libmusa.so 文件过短与容器注入

`libmusa.so` 属驱动用户态层，`libmusart.so` 属 SDK。报 `file too short` 时，先核对加载器报出的路径、实际文件大小、ELF 架构、挂载与宿主健康。以下命令在当前有权访问的出错环境运行。将 `LIB_FILE` 设为报错里出现的库绝对路径，`CONSUMER` 设为应用或已信任的 provider 库。

```sh
readlink -f -- "$LIB_FILE"
stat -Lc '%s bytes %n' -- "$LIB_FILE"
file -L -- "$LIB_FILE"
findmnt -T "$LIB_FILE"
readelf -d "$CONSUMER" | grep -E 'NEEDED|RPATH|RUNPATH'
ldconfig -p | grep -E 'libmusa\.so|libmusart\.so'
```

缓存列表仅说明候选路径。错误绝对路径不明确时，保留从已授权重现中取得的 `LD_DEBUG=libs` 输出或进程映射，核对实际加载的条目。`ldd` 只用于已信任的本地制品。

## 宿主实体库截断

宿主 `mthreads-gmi` 显示驱动错误，且对应 `libmusa.so` 实体为 0 字节或无效 ELF 时，先查空间、包状态、安装时间线、同版本制品摘要和已加载的内核模块。若 gmi 正常仍须检查故障应用实际请求的那一份库。

经授权由宿主管理员恢复与内核匹配的正式驱动组件，保留旧包和回滚窗口。先验宿主列卡与 ELF，再验新容器和最小已知结果。禁止用容器软链掩盖宿主坏库。

## 容器命中占位文件

宿主正常而容器加载到 0 字节文件时，按下表定位。对照容器创建方式、toolkit、`findmnt`、加载器路径，以及存在的版本软链。仅在已知路径查找，无命中时补查配置列出的路径。

| 首轮证据 | 分支与经授权处理 |
|---|---|
| mthreads runtime 已选用，但缺失对应驱动挂载，toolkit 实际版本与注入日志支持缺陷 | 用经核验的配套 toolkit/runtime 处理。由宿主维护方排期并验证影响范围 |
| 版本化路径有真库，消费方走另一条指向空文件的 soname 链 | 用已验证匹配的镜像或重建驱动链；只在核实兼容的隔离诊断中对单个准确路径试只读绑定 |
| RPM 系宿主把真库注入到 `/usr/lib64`，Debian 系镜像加载到另一处空占位 | 核对搜索优先级与实际挂载。优先用清除占位层且维持 SDK 配套的新镜像；长期路径兼容交宿主维护者 |
| 已检查的容器镜像和运行态路径均无真库或托管平台注入未知 | 让平台确认资源配置与注入，或选择经验证兼容的镜像。仅修改搜索路径无法凭空补齐驱动 |

`libmusa.so.1` 可加载只证明该名解析成功。应用如果依赖 `libmusa.so.4` 或无版本名，沿它自己的软链核验。不要从一个工作的长驻容器复制库当作交付修复。用干净容器复核非零 ELF、运行设备、正确小结果和无 CPU fallback。涉及 GPU JPEG 再复核对应的 VA、DRM 和真实解码。

## 挂载宿主 SDK

服务器容器通常使用镜像自带 SDK，宿主 runtime 注入驱动库和设备。检查 `findmnt -T /usr/local/musa` 和指定容器的挂载列表。若整树挂载遮蔽了镜像内配套的 runtime、muDNN 或 MCCL，经授权在新容器取消这项挂载，按 SDK soname检查依赖。发行说明明确要求宿主 SDK 的端侧镜像须按其配套契约处理。
