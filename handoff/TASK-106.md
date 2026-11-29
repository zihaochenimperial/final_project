# TASK-106 · 缺席标签审计盲审表 + eval-v2 规格草案
- ANCHOR 条款：A4
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R7
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：高分缺席 50 张 + 随机缺席 50 张的盲审表（不显示分数，图像只放在本机不进 git）；完整类内 ROC/PR、阈值处实际 TPR 和样本数；`docs/audit/EVAL_V2_SPEC.md`
- 范围外：不实现 eval-v2；人工标注由人完成；不训练新模型；不读测试集
- 产出位置：`scripts/audit/absence_audit.py`，`results/audit/absence_roc.csv`，`docs/audit/ABSENCE_AUDIT.md`，`docs/audit/EVAL_V2_SPEC.md`
- 状态：✅ 2026-11-29（类内 AUROC 仅 0.72–0.74；盲审表待人工标注；eval-v2 规格草案已写）
