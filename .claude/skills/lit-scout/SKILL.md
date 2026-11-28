---
name: lit-scout
description: Novelty scan for SurroundNP. Given keywords and a date window, produce a 4-column table (mechanism / uses mask / uses annulus / absence guarantee) and append to docs/lit/NOVELTY_LOG.md.
---
# lit-scout

输入：关键词（默认用 docs/lit/NOVELTY_LOG.md 中的"每月查询串"）和日期窗口。

1. 依次检索 arXiv cs.CV/cs.LG、Semantic Scholar 的 cited-by（种子：ICNN、SL-CBM、Aniraj 2605.06095、PPC 2611.02305），以及跟踪作者的新文章。
2. 每篇命中填：标题、venue/状态（未核实就写未核实）、机制、是否用 mask、是否用环带、是否有缺席保证、与 SNP 的区别、撞车风险。
3. 在 NOVELTY_LOG.md 追加一节，标题为日期，并写明查询串和命中数。
4. 高风险命中写进报告开头，并建议在 DECISIONS.md 记录应对。
