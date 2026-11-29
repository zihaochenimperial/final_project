# TASK-107 · 搜索预算决策材料
- ANCHOR 条款：A2
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R12
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`docs/audit/SEARCH_BUDGET.md`：三种方案的总 GPU·h（按实测耗时）
- 范围外：方案由人选定并写 ADR；不训练新模型；不读测试集
- 产出位置：`docs/audit/SEARCH_BUDGET.md`
- 状态：✅ 2026-11-29（推荐方案 (c) 29 h；待人选定）
