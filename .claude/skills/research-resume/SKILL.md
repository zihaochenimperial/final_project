---
name: research-resume
description: Resume the boundary-supervision part-filter project from its real state and pick the single next bounded step. Use at the start of a session, after a break, or when unsure what to do next on this project.
---

# 恢复研究并路由下一步

1. 读 `RESEARCH_ANCHOR.md`、`research/STATUS.md`、`research/DECISIONS.md`，以及 `research/LOG.md` 最近 3 条和 `research/experiments/REGISTRY.md`。
2. 用 `git log --oneline -10` 和 `git status` 核对文件中的说法与仓库实际状态是否一致；不一致就以仓库为准，并在 LOG 中记录差异。
3. 只提出**一个**未解决的问题，说明它服务哪个 RQ，并选出最小的下一步：

| 需要 | 用 |
|---|---|
| 先行工作、可比方法、原创性不清楚 | `lit-review` |
| 一个 RQ 需要变成可运行的实验 | `experiment-protocol` |
| 协议已冻结，需要执行 | `run-experiment` |
| 代码缺陷或需要实现的模块 | 直接实现，配最小复现和测试 |
| 已有真实结果 | `analyze-results` |
| 到了里程碑，需要判断结论是否站得住 | `claim-review` |

4. 如果被外部条件阻塞（数据、基座模型、算力），写清阻塞和交接需求，转去做另一项不受阻塞的已授权任务。
5. 结束时更新 `research/STATUS.md`（只写"现在"）并在 `research/LOG.md` 追加交接条目。
