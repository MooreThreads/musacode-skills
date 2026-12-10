# CUDA 仓库迁移

1. 固定上游提交、原始参数和真实入口，从 CLI 向下画出配置、模型、设备、扩展加载、调度和输出路径。在隔离副本记录基线与现有故障。用原版 CUDA 结果或可追溯的参考夹具覆盖已约定的接口。
2. 逐层盘点设备字符串、import、依赖锁、环境变量、`torch.cuda`、编译命令及实际 runtime 分派。先查目标版本已经提供的 MUSA 实现；校验旧的支持矩阵是否仍适用。记录每个入口的调用链和预期保留的原后端。
   枚举、检索或打印源码前统一过滤缓存与构建产物。使用过滤后的文件清单或匹配结果定位并阅读源文件，保留命中对应的分派条件。禁止把 `__pycache__`、`*.pyc`、`.git`、`build`、`*.so` 等产物整批打印进上下文。目标 MUSA 主机 缺少 `rg` 时用 `find ... -prune` 配合文件名过滤，再逐个检索选中的文本源码。

   ```bash
   source_rg() {
       rg -g '!.git' -g '!**/.git/**' -g '!**/__pycache__/**' -g '!**/build/**' \
          -g '!*.py[co]' -g '!*.so' -g '!*.so.*' -g '!*.o' -g '!*.a' -g '!*.pyd' "$@"
   }
   source_rg --files .
   source_rg -n -i 'cuda|nvcc|cublas|cudnn|flash.attn|autocast|non_blocking|wait_event|record_stream' .
   ```

   同时实跑一个最短原入口，检查实际导入路径、模型 buffer 和首个设备算子。无硬编码也可能遇到某算子的后端、dtype 或 layout 能力缺口。
3. 优先增加可选后端和局部配置适配。把 CUDA 专用依赖延迟到 CUDA 分支加载，从模型输入派生临时张量的 device 与 dtype。检查禁用某个加速分支后，原始输入、mask、采样策略和后处理仍生效。无法直接兼容时把缺口定位到接口，给出上游、已有等价实现或转场证据。
4. 扩展走 `musa-extension-integration`（扩展接入）。先逐模块冒烟，再从原 CLI/导入路径验收 build、import、真实调用和输出；至少检查一个非默认 shape/layout，重复调用观测状态污染。既有测试记录执行数、跳过的条件及失败明细。
   对流、布局、混合精度分派用[边界检查](../knowledge/async-layout-precision.md)锁住原行为。
5. 版本更新或外部补丁接入前，按通用后端修复、模型特化和无关优化拆分差异。保持已有能力守卫与原入口兼容。报告包含最小差异和原基线复验的证据。

[未验证] 出处为 2026-11-29 Wave 2 仓库扫描约定。上面的 `rg` 过滤已通过离线缓存及构建产物自测，所测 Stage 镜像未安装 `rg`。

[未验证] 新增的边界检查来自[流、布局与精度卡](../knowledge/async-layout-precision.md)所引的 torch_musa v2.7.1 与 PyTorch 文档，本轮未在 Stage 复跑。

[已实测] KB《grep 只找得到写死设备，能力缺口要实跑》记录过 S5000、torch_musa 2.7.1 上设备无关的 FP64 arange 调用失败。现象以笔记中的算子和版本为限。
