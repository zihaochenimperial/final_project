# TASK-105 · 已有 checkpoint 推理诊断（径向剖面、存在分数、遮挡、WARDEN 统计量、白化角）
- ANCHOR 条款：A3、A5、A6
- 来源：PLAN_v3（`docs/plan/PLAN_v3.md` §10）；复核要点 R3、R4、R5、R13
- 假设与门槛：Pilot Audit Gate（12-20）
- 负责：本地（WSL2 + RTX 3070 Ti），分支 `audit/v3-pilot-audit`
- 验收标准：`results/audit/D1-D5/*.csv` + `docs/audit/D1-D5.md`，五项各一句结论
- 范围外：只推理，不训练；不训练新模型；不读测试集
- 产出位置：`scripts/audit/diagnostics.py` 及上述文件
- 状态：✅ 2026-11-29（边缘外移 3–4 px；识别收益不依赖 LSE；画轮廓模型更依赖部件周围；见 docs/audit/D1-D5.md）
