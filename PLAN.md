# PLAN.md · 当前阶段与下一步

> 完整计划：`docs/EXPERIMENT_PLAN.md`（定稿 v3）。GPU 运行手册：`docs/GPU_RUNBOOK.md`。每周一更新，保持 < 40 行。

**当前阶段：Phase 0 · 审计与冻结（12-01 → 12-20）**，本地能做的部分已全部完成，只剩你的冻结动作
**下一道门槛：G0（2026-12-20）**：审计建议 PASS（9/11 部件达标，见 docs/data_audit.md §7），待你签字
后续门槛：G1 01-17 · G2 02-14 · G3 02-28（ICCV vs NeurIPS）· NeurIPS 最早 05-03/05-05

## 任务卡

| 卡 | 内容 | ANCHOR | 负责 | 状态 |
|---|---|---|---|---|
| TASK-001 | RIVAL10 下载、适配器、索引 | A1 | 本地 | ✅（MANIFEST 待你生成） |
| TASK-002 | 切分 rival10_v1 | A1 | 本地 | ✅ |
| TASK-003 | 数据审计 → G0 建议 | A4 A6 | 本地 | ✅（目检和签字待你） |
| TASK-004 | 事前 θ_p 表 | A5 A6 | 本地 | ✅（results/prereg/） |
| TASK-005 | 指标与 conformal 交叉核对 | A3 A4 | 本地 | ✅（C-IoU 口径和 Part Specificity 待定） |
| TASK-006 | 模型、全部臂损失、训练引擎、搜索 | A2 | 本地 | ✅（CPU 冒烟） |
| TASK-010 | final_eval 驱动 | A3 A4 | 本地 | ✅（P0 的 Grad-CAM 部分待补） |
| TASK-011 | Phase 1 GPU 运行（P0/A/B/C） | A2 | runner @ GPU | ⬜ 等冻结动作 |

## 等你做（按顺序）
1. 在 GPU 服务器上生成并提交数据 MANIFEST（bootstrap 脚本会提示）
2. 目检 `cache/audit_visual/`，签 G0；决定 stride 16 / 8（data_audit §4 第 2 点）
3. 核对 ANCHOR §0、粘贴 §1；与导师确认改名、D3、门槛、内部代码
4. PREREG：确认部件和预测表，填 TOST 等价界 → tag prereg-v1 → OSF
5. 确认 C-IoU 口径（ADR-010）→ tag eval-v1.0 → `scripts/freeze.sh`
6. 建 W&B project、租 GPU → `docs/GPU_RUNBOOK.md`
