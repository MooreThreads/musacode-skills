# CUDA 脚本迁移

- PyTorch 设备适配可参考平台共享库 `musa-pytorch-port` 与 `references/knowledge/cuda-to-musa.md`。已有 ONNX 入口或用户接受切换时，见 `musa-onnx-migration`。
- 显式设备参数可分派到 MUSA，沿用原参数名、默认行为和需要兼容的 CUDA 分支。`import torch_musa` 注册 MUSA，解析设备或访问 `torch.musa` 依赖这一步。可信 state_dict 可用 `torch.load(path, map_location="cpu", weights_only=True)` 加载，再移动模型和输入。
- 参数、buffer、mask、索引和临时张量的设备取自实际调用。mask 和索引从输入派生 device，分别保留布尔或整数 dtype。迁移也可能影响 checkpoint 反序列化、隐式默认设备、autocast、随机数和同步边界。
- 用等价 eager 或框架后端替换 CUDA 专用 fast path 时，沿用原预处理、mask 方向、dropout、scale、布局、dtype、采样、阈值与后处理语义。遇到差异可查[流、布局与精度](../knowledge/async-layout-precision.md)。

脚本迁移建议先对照原参考，再做最小必要改动并实跑，交付迁移源码、设备和误差对比，以及退出后的显存记录。

边界检查入口依据共享库 `musa-pytorch-port` 与 `musa-cpu-parity` 的设备和对照步骤，本次任务未在 目标环境复跑。
