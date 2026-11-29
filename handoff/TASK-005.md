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

### Part Specificity：原文定义与 RIVAL10 适配问题（需要你决定）
- 原文（Aniraj et al. 2026, arXiv 2605.06095, §3 式 1 与附录 B）：对每个部件 k 取掩码池化特征 v_k，训练线性探针 l_k 预测**全部属性**；对每个 GT 部件 g，PS_g = mean_{k∈K⁺_g} mAP_{k,g} − mean_{k∈K⁻_g} mAP_{k,g}；PS = mean_g PS_g。用 GT mask 时 K⁺_g = {g}。原文另有 MPPO（最具预测力部件与 GT mask 的重叠率，式 2）。
- 问题：CUB 的属性是部件内的细粒度属性（如鸟喙形状），而 RIVAL10 的 11 个局部属性就是"该部件是否存在"。用部件 g 自己的特征预测 g 是否存在是平凡的（只有在 g 存在时才有 v_g），所以 PS 不能原样照搬。
- 可选的改编（由你选定后写进 protocol_v1）：
  (a) **类别预测版**：属性换成 10 个类别，比较部件 g 区域特征对"g 的同类组类别"的 mAP 与其他部件区域的 mAP；
  (b) **MPPO 版**：对每个属性 a，在概念响应图上取最具预测力的部件滤波器，计算它的响应峰值落在 GT mask 内的比例（RIVAL10 有 GT mask，最贴近原文的 MPPO）；
  (c) 不用 PS，改报 MPPO + 我们自己的 Surround Leakage。
- 建议：(b)。它不需要额外的探针训练，与 SL 互补，也和原文 MPPO 的定义一致。
