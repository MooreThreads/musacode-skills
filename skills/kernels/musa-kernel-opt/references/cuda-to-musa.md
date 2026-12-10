---
title: 从 CUDA 到 MUSA
summary: 速查 torch.cuda 与 torch.musa、nvcc 与 mcc，以及 cuBLAS 与 muBLAS、cuDNN 与 muDNN、NCCL 与 MCCL 的对应关系。
category: MUSA 101
order: 30
---

# 从 CUDA 到 MUSA

已有 CUDA 经验可以用在 MUSA 的 host/device、grid/block/thread、stream 和 event 等编程概念上。下面按用途找入口，具体支持范围以目标 GPU 和对应的软件文档为准。

| 用途 | CUDA | MUSA |
| --- | --- | --- |
| PyTorch 设备 | `device="cuda"`、`torch.cuda` | `device="musa"`、`torch.musa` |
| C/C++ GPU 编译 | `nvcc`、`cuda_runtime.h` | `mcc`、`musa_runtime.h` |
| 运行时内存 API | `cudaMalloc`、`cudaMemcpy` | `musaMalloc`、`musaMemcpy` |
| 基础线性代数 | cuBLAS | muBLAS |
| 深度学习算子 | cuDNN | muDNN |
| 多 GPU 集合通信 | NCCL | MCCL |

迁移纯 PyTorch 模型时，先让模型和输入在同一块 MUSA GPU 上完成一个前向，再对照原有输出。若有自定义 CUDA 扩展，确认依赖提供 MUSA 实现，或评估源码移植与重新编译。按实际用到的 API、dtype 和形状逐步验证。

## 参考资料

- [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)
- [MUSA Host/Device 编程模型](https://docs.mthreads.com/musa-sdk/version-5.2.0/programming_guide/programming_model/host_device_model/)
- [torch_musa 用法](https://github.com/MooreThreads/torch_musa#usage)
- [MUSA Mapping](https://docs.mthreads.com/musa-sdk/version-5.2.0/toolkits/musa_mapping/)
- [MUSA SDK 组件](https://docs.mthreads.com/musa-sdk/version-5.2.0/programming_guide/what_is_musa/musa_sdk/)
- [torch_musa 项目说明](https://github.com/MooreThreads/torch_musa)
