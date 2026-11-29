# PLAN.md · 当前阶段与下一步

> 完整计划：`docs/EXPERIMENT_PLAN.md`（定稿 v3）。GPU 运行手册：`docs/GPU_RUNBOOK.md`。每周一更新，保持 < 40 行。

**当前阶段：Phase 0 已完成并冻结（prereg-v1、eval-v1.0）→ 等 GPU 开始 Phase 1**
**G0 已通过（2026-11-29，ADR-013）**；下一道门槛：G1（2027-01-17）
后续门槛：G2 02-14 · G3 02-28（ICCV vs NeurIPS）· NeurIPS 最早 05-03/05-05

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
| TASK-011 | Phase 1 GPU 运行（P0/A/B/C） | A2 | runner @ GPU | ⬜ 等 GPU |

## 等你做
1. 核对 ANCHOR §0、粘贴 §1（我没有 Project 里的原文）；与导师确认改名、D3、门槛、内部代码
2. 在你电脑上补推冻结标签（本会话推标签被拒，ADR-014），然后把该提交的 PREREG.md 上传 OSF：
   `git fetch origin && git tag -a eval-v1.0 5bad732 -m eval-v1.0 && git tag -a prereg-v1 5bad732 -m prereg-v1 && git push origin eval-v1.0 prereg-v1`
3. 提供 GPU：在你电脑上开 Claude 会话（桌面应用或 `claude remote-control`）或租 GPU → `docs/GPU_RUNBOOK.md`
