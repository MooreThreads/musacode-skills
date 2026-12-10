# ONNX Runtime MUSA 公开官方参考索引

> 本文档只收录**摩尔线程官方公开文档、公开容器镜像与公网发行包直链**。所有安装与导出操作严禁引用内网私有存储或仅内网可达包。

## 1. 官网公开文档入口（均实测公网可达）
- S5000 文档总入口：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/`
- 版本发布说明：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/releasenote`
- 环境准备（含官方 Docker）：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/environment`
- 快速上手（含 S5000 Wheel 文件名与校验和）：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/quick_start`
- PyTorch 模型导出规范（`opset=17`、`dynamic_axes` 与 `numpy` 防升级）：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/export_onnx`
- 模型接入与双对照规范（含 `disable_cpu_ep_fallback=1`）：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/model_integration`
- 常见问题与静态维度对齐：`https://docs.mthreads.com/onnxruntime-musa/ONNXRuntime-MUSA/faq`

> 注意：同站 M1000 文档（`onnxruntime-musa-m1000`）中的 `.whl` 为 `linux_aarch64`，仅适用于 M1000 架构，不适用于 `x86_64` S5000 机器。

## 2. S5000 公开发行版下载直链（`x86_64` / `cp310` / MUSA SDK 4.3.8）
- **对应官方版本**：`OrtMusaV0.27.7`（`onnxruntime_musa-1.23.0+musa.26d77422`）
- **公网 Wheel 地址**：
  `https://mt-vaas-web.tos-cn-beijing.volces.com/release/ort_musa/OrtMusaV0.27.7/S5000/onnxruntime_musa-1.23.0+musa.26d77422-cp310-cp310-linux_x86_64.whl`
- **公网 SHA256SUMS 地址**：
  `https://mt-vaas-web.tos-cn-beijing.volces.com/release/ort_musa/OrtMusaV0.27.7/S5000/SHA256SUMS`
- **预期 Wheel SHA256**：
  `eb9c51a59b0808b31eaf64635352421fc1526e202ddad9c5e20b34e68914e0d6`

## 3. 官方容器镜像参考（用户自有 S5000 从零部署可选）
- **CV / 语音 / 文本镜像**：
  `registry.mthreads.com/mcconline/inference/onnxruntime:1.23.0-ep0.27.7-amd64-ph1-musa4.3.8`
- **搜推插件镜像（如有需要）**：
  `registry.mthreads.com/mcconline/inference/onnxruntime:1.26.0-plugin0.2.0-amd64-ph1-musa4.3.8`
