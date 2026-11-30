# IDEA-006 · 远场负样本（far-field negatives）
- 观察到的现象：外漏主要来自部件外 16–32 px 一圈很淡的响应（F1 校验失败：目标模糊模型解释不了这部分；`docs/audit/SCREENING_PRECHECK.md` §8）；IBS(4) 单 seed 只弥合 43 % 外漏差距（`results/runs/SCR_ibs_d4_s0_x1.json`）。
- 一句话机制：在 IBS 的基础上，把负样本带从保护带外扩到远场 {g < φ ≤ g + 32 px}，用类平衡 BCE 专门压低这一圈的弱响应。
- ANCHOR 条款：A3（定位）、A5（边界与区域监督的交互）
- 最近邻工作与区别：PPC loss（外环硬负样本，分割解码器上的 InfoNCE）——这里是概念响应图上的逐像素负样本、带保护带且不改正样本；与 `ibs_d6_neg`（16–32 px，即 SL 外环）的区别是负样本带更宽、更远，且不与评测外环重合（避免"直接优化评测量"）。
- 最便宜的证伪实验：IBS(6) + 远场负样本（例如 32 < φ ≤ 64 px），R18 seed 0、s = 1，一次 run，和 IBS(6)、`ibs_d6_neg` 比 SL 与 AP。
- 杀死条件：相对 IBS(6) 的 SL 降幅 < 0.01，或 AP 降幅 > 0.02。
- 成本上限：人力 ≤ 1 天；计算 ≤ 3 次 R18 run。**Screening 结束前不跑**（沙盒）。
- 分支：vibe/IDEA-006
- 判决：（待定）
