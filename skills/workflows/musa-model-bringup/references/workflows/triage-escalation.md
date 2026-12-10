# 技能 7：拉起报错通用根因分诊与“可绕行 vs 硬阻塞”诚实归因

> 适用于模型拉起全流程中的报错根因分诊与绕行/阻塞判定。

## 四层快速定界
1. **环境/加载链问题**（容器 `libmusa.so` 假库、动态库缺符号、镜像或本地权重损坏）→ 优先走 `01/02` 修复或重新镜像校验下载。
2. **纯 Python 生态/版本冲突**（`numpy 2.x`、旧版 `transformers` API、缺领域包）→ 走 [knowledge/extra-deps-tiers.md](../knowledge/extra-deps-tiers.md) `--target`/`venv` 隔离，不碰基础环境。
3. **MUSA 算子/精度/图捕获兼容问题**（`MmCall MUDNN failed`、Complex、`bf16` NaN、SGLang Dynamo 重编译/原生缺口）→ 对照 [knowledge/pitfalls-20.md](../knowledge/pitfalls.md) 类 05–10 切回退后端、`fp32` 局部保精度、关图捕获或转 PyTorch 直跑。
4. **不可绕行硬阻塞**（Gated 仓库无授权且无开放同架替代权重、框架底层的缺失新架构注册、底层算子与导出路径双双不支持）→ **拿到首个清晰报错证据后立即止损**，诚实输出 `BLOCKED` 定性、报错片段与建议的下游引擎/人工入口，严禁继续改装另一套框架运行时或在单点排查上消耗超过 3 轮实验。
