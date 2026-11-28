---
name: claim-review
description: Audit a candidate claim of this project at a milestone against the anchor, the frozen protocol, controls and actual evidence, then decide go, narrow or pivot. Use before writing claims into the report or telling the supervisor.
---

# 里程碑审计

对每条候选结论逐项检查：
1. 能追溯到锚点的哪个 RQ？说法是否超出原文范围？
2. 有冻结的协议吗？结果出来后改过阈值、部件子集或指标吗？
3. 对照是否匹配（图像、划分、容量、预算、边缘像素量）？
4. `R+E` 能解释掉这个增益吗？只是监督量更多吗？
5. 证据等级（smoke / dev / confirm）够支撑这句话吗？
6. 部件大小或边界质量分层后，结论还成立吗？

输出：每条结论给出 `保留` / `收窄（写出收窄后的说法）` / `撤回`，最后给出整体 `继续` / `收窄` / `转向`。写入 `research/DECISIONS.md`，并更新 `research/STATUS.md`。
