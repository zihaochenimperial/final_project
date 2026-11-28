---
name: lit-review
description: Verify prior work, official code and nearest competing methods for part-selective filters, boundary/edge supervision and RIVAL10, and record literature cards. Use before originality claims, choosing baselines, or adopting a loss from a paper.
---

# 文献核对

- 范围：可解释滤波器（ICNN、Network Dissection 及后续工作）、部件监督与部件分割、边界/边缘损失（HED、类别平衡 BCE、边界 IoU 损失）、概念瓶颈与部件原型、RIVAL10 上的工作。
- 每篇写一张卡片到 `research/literature/<短名>.md`：问题；方法（损失写成公式）；数据与指标；官方代码地址；与本题的关系（可复用 / 必须对比 / 可能撞车）；**核实状态**（读了原文 / 只读了摘要 / 二手来源）。
- 发表状态、年份、会议只写核实过的；没核实就标"未核实"。
- 原创性判断要写清楚检索范围（关键词、数据库、日期），只能说"在此范围内未发现"，不能说"不存在"。
- 更新 `research/literature/README.md` 的索引表。
