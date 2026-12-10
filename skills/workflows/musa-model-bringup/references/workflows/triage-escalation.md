# 技能 7：拉起报错通用根因分诊与“可绕行 vs 硬阻塞”诚实归因

> 遇到拉起报错时，可按现象查对应条目。

## 按现象分诊
1. **环境/加载链问题**（容器 `libmusa.so` 假库、动态库缺符号、镜像或本地权重损坏）→ 参考 [环境探测](preflight-probe.md) 或 [镜像预取](../knowledge/mirror-prefetch.md)。
2. **纯 Python 生态/版本冲突**（`numpy 2.x`、旧版 `transformers` API、缺领域包）→ 走 [references/knowledge/extra-deps-tiers.md](../knowledge/extra-deps-tiers.md) `--target`/`venv` 隔离，不碰基础环境。
3. **MUSA 算子/精度/图捕获兼容问题**（`MmCall MUDNN failed`、Complex、`bf16` NaN、SGLang Dynamo 重编译/原生缺口）→ 对照 [references/knowledge/pitfalls.md](../knowledge/pitfalls.md) 类 05–10 切回退后端、`fp32` 局部保精度、关图捕获或转 PyTorch 直跑。
4. **硬阻塞如实定性**：遇到 Gated 仓库无授权、缺失新架构注册或底层算子/导出不支持时，拿到首个清晰报错证据后如实输出 `BLOCKED` 定性与报错片段，不含糊过去。用户需要替代路线时可给出可用引擎或人工入口。
