<h1 align="center">MusaCode Skills</h1>

<p align="center">
  Official Agent Skills collection from Moore Threads, providing AI Agents with engineering capabilities for MUSA environment inspection, AI framework adaptation on the MUSA platform, low-level kernel optimization, performance tuning, and troubleshooting.
</p>

<p align="center">
  <a href="https://github.com/MooreThreads/musacode-skills/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <a href="https://agentskills.io"><img src="https://img.shields.io/badge/Agent%20Skills-compatible-brightgreen.svg" alt="Agent Skills" /></a>
  <a href="https://nodejs.org"><img src="https://img.shields.io/badge/node-%3E%3D22.20.0-blue.svg" alt="Node.js" /></a>
</p>

<p align="center">
  <a href="./README-CN.md">简体中文</a>
</p>

---

## Overview

This repository contains officially maintained Agent Skills for Moore Threads MUSA GPUs. All skills are organized by functional domain and AI framework under [`skills/`](./skills). Each Skill directory is strictly self-contained and compatible with mainstream AI coding agents (Claude Code, Codex, Cursor, Antigravity, etc.), supporting on-demand single-skill or full installation.

## Skills List

[MusaCode Skills List](./skills)

### Self-contained Package Structure

```text
skill-name/        # Skill package root directory
├── SKILL.md       # Skill definition file (required, single entry point)
├── references/    # Reference documentation, workflows, and FAQs (optional)
├── scripts/       # Executable helper scripts (optional)
├── templates/     # Report and reproduction templates (optional)
└── demo/          # Minimal reproducible examples (optional)
```

## Installation

### Install Skills Using `npx`

Requires Node.js >= 22.20.0 (required by `skills` CLI).

```bash
# Install a single Skill
npx skills add MooreThreads/musacode-skills --skill <skill-name>

# Install all Skills
npx skills add MooreThreads/musacode-skills
```

### Manual Installation

```bash
# Clone the repository
git clone https://github.com/MooreThreads/musacode-skills.git

# Install via npx from local path
npx skills add ./musacode-skills --skill <skill-name>

# Or copy directly into your coding agent's skills directory
cp -R musacode-skills/skills/environment/musa-environment-check ~/.claude/skills/
```

## Prerequisites & Safety Notes

- Target machines should have Moore Threads MUSA GPU drivers (`mthreads-gmi`) and the corresponding MUSA SDK / runtime (`torch_musa`, `sglang`, `onnxruntime-musa`, `mcc`, `msys`/`mcu`) installed as required by each Skill.
- All Skills follow a **read-only probe-first** principle. Before installing packages, modifying system/container configurations, or starting GPU workloads, review the commands and avoid overwriting base `torch`, `torch_musa`, or `numpy` packages.

## Issues

[Submit an Issue](https://github.com/MooreThreads/musacode-skills/issues) to report bugs, request new framework skills, or suggest improvements.

## Related

- [Moore Threads Official Website](https://www.mthreads.com/)
- [Moore Threads GitHub](https://github.com/MooreThreads)

## License

[MIT License](./LICENSE)
