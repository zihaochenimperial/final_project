# TASK-005 · 指标与 conformal 的交叉核对
- ANCHOR 条款：A3、A4
- 假设与门槛：冻结 eval-v1.0 的前置条件
- 负责：metric-auditor
- 内容：pointing game、Energy-in-Mask 对照 Quantus；C-IoU 对照 SL-CBM 官方实现（Uzukidd/sl-cbm），**当前 compact_iou 是临时定义**；split conformal 对照 TorchCP；Part Specificity 按 Aniraj 2026 原文定义实现。
- 验收命令：`pytest -q tests/test_crosscheck.py`（新增，需要 .[crosscheck]）
- 范围外：修改主指标定义
- 截止：2026-12-15
- 交接：差异报告写进 handoff/TASK-005.md 末尾；由你决定是否打 tag eval-v1.0

## 状态（2026-11-29）
- ✅ SL-CBM 软指标逐值一致；TorchCP 阈值一致；Quantus PointingGame / AttributionLocalisation 一致（`tests/test_crosscheck.py`，ADR-010）
- ⬜ 你：查 SL-CBM 论文，确认表中 "C-IoU" 对应 iou 还是 prec_iou；Part Specificity 仍待按 Aniraj 2026 原文实现（未完成，原因：需读原文定义）
