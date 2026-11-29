# TASK-003 · 部件 mask 审计与 G0 判定
- ANCHOR 条款：A4、A6
- 假设与门槛：G0、H6
- 负责：data-auditor（人工目检每部件 50 张由你完成）
- 验收命令：`python scripts/audit_masks.py --index parts.csv` 输出 G0 行；docs/data_audit.md 填完
- 范围外：选择部件时参考任何模型结果
- 截止：2026-12-12
- 交接：把纳入部件表写进 PREREG §2；G0 建议写进 DECISIONS 签字区，由你签字

## 状态（2026-11-29）
- ✅ 审计完成：`docs/data_audit.md`，9/11 部件通过 G0
- ⬜ 你：目检 `cache/audit_visual/*.jpg`、签 G0、决定 stride（data_audit §4 第 2 点）
