# CUDA 脚本迁移

1. 保存原命令、源文件哈希、输入规格和一条有效参考输出。走共享 `musa-pytorch-port` 的 PyTorch 路线。若目标是已有 ONNX 入口或用户接受切换，按 `musa-onnx-migration`（ONNX 迁移） 走。
2. 建立显式设备入口，沿数据流检查模型参数、buffer、mask、索引和临时张量。检查 checkpoint 反序列化、autocast、隐式默认设备、同步和随机走向。原 CUDA 分支仍需可用时，用目标设备分派相应逻辑；保留参数名和默认行为，文档注明任何经确认的变化。
   在 MUSA 分支先 `import torch_musa`，再解析 MUSA 设备、访问 `torch.musa` 并检查可用性。CPU/CUDA 分支可保留各自依赖。加载可信 state_dict 时先 `torch.load(path, map_location="cpu", weights_only=True)`，再移动模型和输入。新建 mask/索引取输入的 device，单独设其 bool/int dtype。
3. 核实预处理、采样、阈值、后处理和精度策略未漂移。需要关闭 CUDA 专用 fast path 时使用等价 eager 或框架后端，逐项核对 mask 方向、dropout、scale、布局和 dtype。替换直接反映在源码和报告里。
   对异步流、非连续张量和 AMP 按[边界检查](../knowledge/async-layout-precision.md)准备两组有判别力的输入。
4. 用原入口验证并检查设备碰到的首个失败点。留存关键张量在回传前的设备、有效输出、差分和任务退出后的显存。按 [迁移验收](migration-verification.md) 收口。

[未验证] 边界检查入口依据共享库 `musa-pytorch-port` 与 `musa-cpu-parity` 的设备和对照步骤，本轮未在 Stage 复跑。
