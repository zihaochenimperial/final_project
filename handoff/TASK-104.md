# TASK-104 · 公平性与可复现审计
- ANCHOR 条款：A2
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R8、R12
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`docs/audit/D0_fairness.md` 逐项 PASS/FAIL：config diff、调参次数、辅助项尺度与学习曲线、参数量；同一 seed 下初始化 / sampler 顺序 / 增强随机流是否一致；断点续跑状态是否完整；RIVAL10 与 ImageNet 预训练集重叠
- 范围外：不改训练代码；不训练新模型；不读测试集
- 产出位置：`scripts/audit/fairness_audit.py`，`docs/audit/D0_fairness.md`
- 状态：✅ 2026-11-29（配置与初始化公平；续跑数据顺序问题已修；见 docs/audit/D0_fairness.md）
