<h1 align="center">MusaCode Skills</h1>

<p align="center">
  摩尔线程官方 Agent Skills 集合，为 AI Agent 提供 MUSA 环境自检、MUSA平台上的AI框架适配、底层算子优化、性能调优与故障排查等工程化能力。
</p>

<p align="center">
  <a href="https://github.com/MooreThreads/musacode-skills/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <a href="https://agentskills.io"><img src="https://img.shields.io/badge/Agent%20Skills-compatible-brightgreen.svg" alt="Agent Skills" /></a>
  <a href="https://nodejs.org"><img src="https://img.shields.io/badge/node-%3E%3D22.20.0-blue.svg" alt="Node.js" /></a>
</p>

<p align="center">
  <a href="./README.md">English</a>
</p>

---

## 概述

本仓库包含摩尔线程官方维护的 MUSA GPU Agent Skills。所有 Skill 按功能域与 AI 框架分类存放在 [`skills/`](./skills) 目录下，每个 Skill 目录均为严格自包含包，兼容主流 AI Coding Agent（Claude Code、Codex、Cursor、Antigravity 等），支持按需单技能或全量安装。

## Skills 列表

[MusaCode Skills 列表](./skills)

### 自包含包结构

```text
skill-name/        # 技能包根目录
├── SKILL.md       # 技能定义文件（必需，唯一入口）
├── references/    # 参考文档、子流程与 FAQ（可选但推荐）
├── scripts/       # 可执行脚本（可选）
├── templates/     # 报告与复现模板（可选）
└── demo/          # 最小可复现样例（可选）
```

## 安装

### 使用 `npx` 安装 Skills

需要 Node.js >= 22.20.0（`skills` CLI 运行要求）。

```bash
# 安装单个 Skill
npx skills add MooreThreads/musacode-skills --skill <skill-name>

# 安装全部 Skills
npx skills add MooreThreads/musacode-skills
```

### 手动安装

```bash
# 克隆仓库
git clone https://github.com/MooreThreads/musacode-skills.git

# 从本地路径安装指定 Skill
npx skills add ./musacode-skills --skill <skill-name>

# 或直接复制到本地 Coding Agent 的技能目录
cp -R musacode-skills/skills/environment/musa-environment-check ~/.claude/skills/
```

## 运行前提与安全提示

- 目标环境需具备摩尔线程 MUSA GPU 驱动（`mthreads-gmi`）及对应场景所需的软件栈（`torch_musa`、`sglang`、`onnxruntime-musa`、`mcc`、`msys`/`mcu` 等）。
- 所有 Skill 均遵循 **只读探测优先** 原则；在安装额外依赖、修改容器/系统配置或启动 GPU 负载前，请确认影响范围并避免覆盖基础环境中的 `torch`、`torch_musa` 与 `numpy`。

## 问题反馈

欢迎通过 [GitHub Issues](https://github.com/MooreThreads/musacode-skills/issues) 提交问题反馈或新框架 Skill 建议。

## 相关地址

- [摩尔线程官网](https://www.mthreads.com/)
- [MooreThreads GitHub](https://github.com/MooreThreads)

## 许可证

本项目遵循 [MIT License](./LICENSE) 开源协议。
