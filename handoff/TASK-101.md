# TASK-101 · B 的真实 target 审计
- ANCHOR 条款：A2（三臂忠实于原题）
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R1
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`docs/audit/D0_targets.md` 明确回答 pilot 的 B 是内侧带 / 对称带 / 外侧带，附代码行号；30 张分层抽样图在原图、特征格、上采样后三个坐标系的叠加图；正像素落在 φ<0 / φ≈0 / φ>0 的比例表
- 范围外：不修改 B 的实现；不训练新模型；不读测试集
- 产出位置：`scripts/audit/targets.py`，`docs/audit/D0_targets.md`，`docs/audit/figs_local/ (本机，不进 git)`，`results/audit/D0_targets.csv`
- 状态：✅ 2026-11-29（对称带；见 docs/audit/D0_targets.md）
