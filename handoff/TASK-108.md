# TASK-108 · 实现向内移动正样本带（IBS）系列与对照，只写代码和测试
- ANCHOR 条款：A2、A5、A6
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R9、PLAN_v3 §4.2–4.3
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`pytest tests/test_ibs_targets.py` 通过；fairness-check PASS；`docs/audit/IBS_TARGETS.md` 写明 d 网格在 stride 16 下是否可区分及推荐网格
- 范围外：不训练；不改已有臂的行为；不训练新模型；不读测试集
- 产出位置：`conf/arm/{ibs_shift,ibs_neg,ibs_le,ibs_full,erode,c_prime}.yaml`，`src/warden/data/`、`src/warden/losses/` 新增代码，`tests/test_ibs_targets.py`，`docs/audit/IBS_TARGETS.md`
- 状态：✅ 2026-11-29（代码与测试完成；原网格 0→2 塌缩；推荐 {0,4,8,16} 或带截断的 {0,4,8}；见 docs/audit/IBS_TARGETS.md）
