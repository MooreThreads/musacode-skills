# CUDA 仓库迁移

## 源码扫描

硬编码较多时，可用下例过滤 `__pycache__`、`*.pyc`、`.git`、`build/` 和二进制工件。目标 MUSA 主机无 `rg` 时，可用 `find ... -prune` 排除目录并按文件名选文本源码。

```bash
source_rg {
    rg -g '!.git' -g '!**/.git/**' -g '!**/__pycache__/**' -g '!**/build/**' \
       -g '!*.py[co]' -g '!*.so' -g '!*.so.*' -g '!*.o' -g '!*.a' -g '!*.pyd' "$@"
}
source_rg --files .
source_rg -n -i 'cuda|nvcc|cublas|cudnn|flash.attn|autocast|non_blocking|wait_event|record_stream' .
```

## 入口与分派

- 可沿用户 CLI 或包导入名定位配置、模型、扩展加载、设备分派、调度和输出。目标版本已有的 MUSA 实现可以复用，能力由实装版本决定。
- CUDA 专用依赖可在 CUDA 分支延迟加载。临时张量的 device 与 dtype 从模型输入派生。切换加速分支后，原始输入、mask、采样策略和后处理仍决定业务行为。
- 字符串检索能找到硬编码，实际调用能暴露 dtype、layout 或 shape 的能力缺口。分派异常时可查看真实入口的导入来源、buffer 与首个设备算子。流、布局和混合精度见[边界检查](../knowledge/async-layout-precision.md)。
- 扩展构建、包导入与首次设备调用的故障分层见 `musa-extension-integration`。后端守卫常随 shape 或 layout 改变，重复调用有助于发现状态污染。

整仓迁移建议保留原 CLI 与兼容分支，排查模型参数、buffer 和临时张量的设备一致性，用同源输入与参考输出对照，交付补丁或源码及复现记录。

出处为 2026-11-29 仓库扫描约定。上面的 `rg` 过滤已通过离线缓存及构建产物自测，所测 MTT S5000 镜像未安装 `rg`。

新增的边界检查来自[流、布局与精度卡](../knowledge/async-layout-precision.md)所引的 torch_musa v2.7.1 与 PyTorch 文档，本次任务未在 目标环境复跑。

历史实测经验记录过 S5000、torch_musa 2.7.1 上设备无关的 FP64 arange 调用失败。现象以实测的算子和版本为限。
