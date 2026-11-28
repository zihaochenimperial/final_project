# NOVELTY_LOG.md · 查新记录（只追加）

> 每月 1 日由 lit-scout 执行。四栏：机制 / 是否用 mask / 是否用环带 / 是否有缺席保证。命中"环带 + 概念/部件"时，立即在 DECISIONS.md 记录应对。

## 每月查询串
"peripheral prototype boundary" · "boundary-aware prototype" · "hard negative boundary band" · "surround suppression CNN interpretability" · "intra-object leakage" · "part concept bottleneck" · "concept localization mask supervision" · "explanation-guided learning mask quality" · "Neyman-Pearson classification deep" · "CFAR deep learning" · "conformal false positive concept" · "RIVAL10" · "PartImageNet concept"

跟踪作者：Aniraj/Marcos、Rao/Schiele、Pardyl/Rymarczyk、Tomczyk、SL-CBM 组、Shimaya（NEC）、Moayeri/Feizi。

## 2026-11-28 · 第一条记录（来源：总报告 §2，约 10 次定向检索 + 一轮 ResearchRabbit）

| 工作 | 机制 | mask | 环带 | 缺席保证 | 风险 |
|---|---|---|---|---|---|
| PPC loss（arXiv 2611.02305，NEC） | 物体外侧各向同性环带做原型对比的负样本（分割） | 是 | **是** | 否 | **中 → 列为 D3 对照** |
| Wang et al. TIP 2024 boundary-aware prototype | 半监督医学分割的边界原型 | 是 | 部分 | 否 | 中 |
| Contextrast（CVPR 2024）/ Contextrast++（2608.22679） | BANE 边界邻近负样本采样 | 是 | 部分 | 否 | 低-中 |
| Aniraj 等 2026（2605.06095） | 测量 ViT 中的部件内泄漏 | 是 | 否 | 否 | 低-中 |
| IsoPartFormer（2611.22853） | 逐部件隔离编码 | 否 | 否 | 否 | 低-中 |
| DisParQ（2610.09802） | 在冻结 DINOv2 上自监督学习部件概念 | 否 | 否 | 否 | 低 |
| SL-CBM（AAAI 2026） | 概念显著图 + C-IoU，RIVAL10 | 是 | 否 | 否 | 中（实验层面） |
| ALIGN（AAAI 2026）、CAMAL（2605.08325）、Rao 2023、AIM（ICCV 2025） | mask 引导训练，负样本为 mask 外全部区域 | 是/否 | 否 | 否 | 低 |
| Conformal limited-FP（ICML 2022）、conformal CBM（2510.00773）、conformal NP | 带误报保证的阈值 | — | 否 | 是（工具） | 低 |

结论：没有发现"环带作为概念滤波器 NP 零假设 + cos²θ 预测 + guard band + 同类缺席 conformal"的先例。这是中等强度的证据，不算穷尽检索。
