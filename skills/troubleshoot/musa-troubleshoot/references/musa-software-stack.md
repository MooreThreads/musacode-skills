---
title: MUSA 软件栈分层
summary: 梳理驱动、编译工具链、加速库和 PyTorch 框架的职责，按故障所在层级开始排查。
category: MUSA 101
order: 20
---

# MUSA 软件栈分层

| 层 | 负责什么 | 第一个检查 |
| --- | --- | --- |
| GPU 与驱动 | 让系统识别并访问摩尔线程 GPU | 在宿主机用 `mthreads-gmi -L` 列卡 |
| 编译工具与运行时 | `mcc` 编译 GPU 代码，运行时提供设备、内存和任务提交等 API | 编译失败查头文件与构建参数，加载失败查报错中的库名 |
| 加速库 | muBLAS 做基础线性代数，muDNN 提供深度学习算子，MCCL 提供多 GPU 集合通信 | 用最小输入核对所需 API、dtype 和形状 |
| 框架与应用 | PyTorch 经 `torch_musa` 使用 MUSA GPU，模型和应用在框架上运行 | 检查 `torch.musa.is_available()`，再实际计算一个小张量 |

GPU 驱动在初始化阶段报错时，先对照本次故障时段内与 GPU 驱动加载相关的内核日志行，以及目标节点当前运行的 Linux 内核版本（`uname -r`），判断驱动模块是否与正在运行的内核匹配。

使用容器时，依次确认宿主识别 GPU、容器获分配设备、容器内的 Python 能完成 MUSA 运算。核对版本时，以所用 GPU、驱动、SDK 与框架的配套说明为准。

## 参考资料

- [MUSA 软件栈](https://docs.mthreads.com/musa-sdk/version-5.2.0/programming_guide/what_is_musa/musa_sdk/)
- [MTGMI 查询说明](https://docs.mthreads.com/gmc/gmc-doc-online/gmi/faq/)
- [torch_musa 用法](https://github.com/MooreThreads/torch_musa#usage)
- [MUSA SDK 镜像使用说明](https://docs.mthreads.com/musa-sdk/version-5.2.0/docker_guide/)
- [torch_musa 发布说明](https://github.com/MooreThreads/torch_musa/releases)
