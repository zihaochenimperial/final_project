# TASK-102 · 缺席图 loss 与梯度审计
- ANCHOR 条款：A4（缺席误报）、A2
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R3
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`results/audit/D0_absence_grad.csv` + `docs/audit/D0_absence.md` 回答：B 在缺席图上是否比 A 多了负梯度、多多少；每项 loss 在缺席/在场图上的定义（全零 target、class-balanced 权重、ignore、reduction）、对概念层的梯度范数、项间夹角、截断为 0 的比例、EMA 是否断梯度
- 范围外：不改任何 loss；不训练新模型；不读测试集
- 产出位置：`scripts/audit/absence_grad.py` 及上述文件
- 状态：✅ 2026-11-29（缺席图上无额外梯度；见 docs/audit/D0_absence.md）
