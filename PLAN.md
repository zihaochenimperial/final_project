# PLAN.md · 当前阶段与下一步

> 完整计划：`docs/EXPERIMENT_PLAN.md`（定稿 v3）。GPU 运行手册：`docs/GPU_RUNBOOK.md`。每周一更新，保持 < 40 行。

**当前阶段：Pilot Audit Gate 审计完成（`docs/audit/PILOT_AUDIT_GATE_REPORT.md`）→ 等你签字 ADR-016（PLAN_v3）**
Data Audit Gate 已通过（2026-11-29，ADR-013）；Pilot Audit Gate 待签字（12-20）
后续门槛（PLAN_v3）：Screening Gate 01-17 · Mechanism Gate 02-14 · Transfer Gate 02-28 · Confirmation Gate 03-31 · NeurIPS 2027 约 5 月初

## 任务卡

| 卡 | 内容 | ANCHOR | 负责 | 状态 |
|---|---|---|---|---|
| TASK-001 | RIVAL10 下载、适配器、索引、MANIFEST | A1 | 本地 | ✅（ADR-012） |
| TASK-002 | 切分 rival10_v1 | A1 | 本地 | ✅ |
| TASK-003 | 数据审计 → G0 | A4 A6 | 本地 | ✅ G0 PASS |
| TASK-004 | 事前 θ_p 表 | A5 A6 | 本地 | ✅（results/prereg/） |
| TASK-005 | 指标与 conformal 交叉核对、MPPO | A3 A4 | 本地 | ✅（ADR-010、ADR-013） |
| TASK-006 | 模型、全部臂损失、训练引擎、搜索 | A2 | 本地 | ✅（CPU 冒烟） |
| TASK-010 | final_eval 驱动（含 P0 Grad-CAM） | A3 A4 | 本地 | ✅ |
| TASK-011 | Phase 1 GPU 运行（P0/A/B/C） | A2 | 本机 GPU | ⏸ 被 PLAN_v3 取代（待签字） |
| IDEA-005 | 方向 pilot（vibe 分支） | A2 A5 | 本机 GPU | ✅ 不确定 |
| TASK-101–109 | Pilot Audit Gate 审计（PLAN_v3） | A2–A6 | 本机 | ✅ 等签字 |

## 等你做
0. 读 `docs/audit/PILOT_AUDIT_GATE_REPORT.md`，签 ADR-016，并做报告末尾的 7 个决定（含 100 张缺席图盲审）
1. 核对 ANCHOR §0、粘贴 §1（我没有 Project 里的原文）；与导师确认改名、D3、门槛、内部代码
2. 在你电脑上补推冻结标签（本会话推标签被拒，ADR-014），然后把该提交的 PREREG.md 上传 OSF：
   `git fetch origin && git tag -a eval-v1.0 5bad732 -m eval-v1.0 && git tag -a prereg-v1 5bad732 -m prereg-v1 && git push origin eval-v1.0 prereg-v1`
3. 提供 GPU：在你电脑上开 Claude 会话（桌面应用或 `claude remote-control`）或租 GPU → `docs/GPU_RUNBOOK.md`
