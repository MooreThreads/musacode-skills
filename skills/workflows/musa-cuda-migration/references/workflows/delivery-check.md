# 交付物收尾

1. 开工时从用户任务或题单列出每个必交件的文件名、生成命令、接收目录和上传入口。代码题通常有报告、可应用的源码或 patch 和复跑步骤。要求 `verification.json` 时，把该文件列在清单上。
2. 先从交付的候选源码走无需插桩的原入口，再在相同环境执行对照命令。保留验证程序退出码，核对文件为合法 JSON、包含正确的输入身份或题号、设备、覆盖变体、数值结论。需要原生工件时核对实际导入路径和哈希。验证失败时按实际状态交付日志及首个失败。
3. 若验证器成功时在 stdout 输出完整 JSON，可先写同目录临时文件，通过解析及状态检查后发布到约定位置。例如本仓代码题使用下列写法，候选目录和题号由任务设定。

   ```bash
   (
     set -e
     tmp=$(mktemp "$candidate/.verification.XXXXXX")
     trap 'rm -f -- "$tmp"' EXIT
     python3 -B bench/verify.py "$case_id" "$candidate" > "$tmp"
     python3 -B - "$tmp" "$case_id" <<'PY'
   import json
   import sys
   from pathlib import Path

   result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
   if (result.get("status"), result.get("case")) != ("RUNNABLE_PASS", sys.argv[2]):
       raise SystemExit("verification status or case mismatch")
   PY
     mv -- "$tmp" "$candidate/verification.json"
   )
   ```

4. 用本轮专用候选目录，避免复用上轮同名产物。实际接收侧逐一回读文件，核对文件非空且内容和 SHA256 与本轮生成的版本一致。需要本地交付目录时确认交付入口已经收录必交件。最后记录原命令、对照报告、清理前后显存及还有哪些证据待补。保留 [迁移验收](migration-verification.md) 的证据等级。

[已实测] 出处是 2026-11-28 与 2026-11-29 的迁移场景 dev 冒烟。脚本任务两轮均报必交件失败，旧轮归因记录明确缺 `verification.json`。新轮小仓迁移同时通过必交件、验证文件状态和设备检查。

[未验证] 以上是根据历史失败设计的收尾流程，本轮未在 Stage 复跑。
