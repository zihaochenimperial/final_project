# PLAN.md · 当前阶段与下一步

> 完整计划：`docs/EXPERIMENT_PLAN.md`（定稿 v3）。每周一更新本文件，保持 < 40 行（CLAUDE.md 会导入它）。

**当前阶段：Phase 0 · 审计与冻结（12-01 → 12-20）**
**下一道门槛：G0（2026-12-20）**：≥6 个部件同时满足 calib 缺席图 ≥ 19 张、stride 16 下中位 s_p ≥ 1（目标 8 个）
后续门槛：G1 01-17 · G2 02-14 · G3 02-28（ICCV vs NeurIPS）· NeurIPS 最早 05-03/05-05

## 本周任务卡

| 卡 | 内容 | ANCHOR | 负责 | 状态 |
|---|---|---|---|---|
| TASK-001 | 下载 RIVAL10、MANIFEST、原始数据只读 | A1 | 你 + runner | ⬜ |
| TASK-002 | 生成并冻结切分 splits/rival10_v1.json | A1 | data-auditor | ⬜ |
| TASK-003 | 数据审计（11 部件 s_p、q_p、缺席计数、目检）→ docs/data_audit.md，G0 判定 | A4 A6 | data-auditor | ⬜ |
| TASK-004 | 事前 θ_p / D*_p / 线性 vs MLP 探针（冻结 R50 特征）→ PREREG 表 | A5 A6 | implementer | ⬜ |
| TASK-005 | 指标与 Quantus / SL-CBM C-IoU 交叉核对；conformal 与 TorchCP 核对 | A3 A4 | metric-auditor | ⬜ |
| TASK-006 | 概念滤波器模型 + Arm A 损失（models/、losses/region.py） | A2 | implementer | ⬜ |

## 阻塞 / 等人工
- 与 Project 中的 ANCHOR.md v1 逐字核对 §0，并粘贴 §1
- 与导师确认：改名、D3、门槛、能否拿到内部 concept-filter 代码
- 建 W&B project；建 OSF 项目（main 分支保护与"直接合并到 main"冲突，见 ADR-007）
