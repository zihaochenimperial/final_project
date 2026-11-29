# TASK-103 · 评测实现审计 + 合成图测试
- ANCHOR 条款：A3（定位与识别）
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R2、R6、PLAN_v3 §5.4
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`docs/audit/D0_metrics.md`：每个指标 PASS/FAIL；实测 σ_up 与 s/√6 = 6.53 px 对比；是否存在逐图归一化后取 max；pilot checkpoint 上 E_M/E_G/E_O/E_far 分解，回答 B 的泄漏上升来自 E_O 增加还是 E_M 减少
- 范围外：发现 bug 只报告，不改 eval-v1（修复需人工 `.unlock/EVAL`）；不训练新模型；不读测试集
- 产出位置：`scripts/audit/metrics_audit.py`，`results/audit/D0_energy.csv`，`docs/audit/D0_metrics.md`
- 状态：✅ 2026-11-29（评测无 bug；泄漏上升 = 外环能量翻倍；见 docs/audit/D0_metrics.md）
