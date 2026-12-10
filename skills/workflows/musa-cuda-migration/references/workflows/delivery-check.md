# 交付物收尾

适用：用户要求验证文件、附件或复现材料。

- 可按用户需要取用[报告模板](../../templates/report-template.md)和[三段复现](../../templates/user-repro-3steps.md)。独立子进程与单进程顺序执行属于不同的复现条件。原生工件身份有疑问时，可查看实际导入路径和哈希。
- 本次任务候选目录可避开旧同名产物。附件收录或内容存疑时，可在接收侧回读文件，必要时比对 SHA256。
- 用户要求 `verification.json` 且验证器在 stdout 输出完整 JSON 时，可在同目录校验后发布。下例使用本仓检查器，候选路径和用例由任务指定。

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

出处是 2026-11-28 与 2026-11-29 的迁移场景 dev 冒烟。脚本任务两轮均报必交件失败，旧轮归因记录明确缺 `verification.json`。新轮小仓迁移同时通过必交件、验证文件状态和设备检查。

以上是根据历史失败设计的收尾流程，本次任务未在 目标环境复跑。
