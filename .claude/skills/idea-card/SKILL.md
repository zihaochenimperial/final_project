---
name: idea-card
description: Turn a raw idea from ideas/INBOX.md into a standard card ideas/cards/IDEA-xxx.md with mechanism, ANCHOR link, nearest work, cheapest falsification, kill condition and cost cap.
---
# idea-card

1. 从 ideas/INBOX.md 取一条想法，编号取当前最大编号 +1。
2. 按 ideas/cards/TEMPLATE.md 填写：观察到的现象、一句话机制（最好带公式）、ANCHOR 条款（对不上就直接移进 parking_lot.md 并结束）、最近邻工作与区别、最便宜的证伪实验、杀死条件、成本上限（人力 ≤ 1 天，计算 ≤ 3 次 R18 run）。
3. 只在 `vibe/IDEA-xxx` 分支试；只用 train/val。
4. 判决（杀死 / 存档 / 晋升）由 red-team 冷读后给出；晋升需要 ADR。
