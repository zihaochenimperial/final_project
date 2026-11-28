---
name: drift-check
description: Weekly (Friday) drift audit. Compare this week's commits, runs and task cards against ANCHOR hard constraints A1–A7 and the current phase/gate in PLAN.md. Outputs a deviation list and the weekly report draft.
---
# drift-check

1. 收集：`git log --since="7 days ago" --oneline`、本周新增或修改的 handoff/TASK-*.md、EXPERIMENT_LOG.md 的本周行、ideas/ 的变化。
2. 逐条检查：
   - 每张任务卡是否挂了 A1–A7 中的某一条？
   - 是否做了当前阶段之外的工作（例如 Phase 0 就在跑 Phase 2 的臂）？
   - 是否有沙盒结果混进 results/ 主表？
   - 是否碰了冻结路径（跑 prereg_guard.py）？
   - fairness-check 是否全部 PASS？
   - logs/TEST_ACCESS.log 是否有新增访问？
3. 输出"偏离清单"（条目、证据、建议），然后起草周报：本周完成的任务卡、关键数字的 results/ 链接、新增 ADR、下周计划。周报由人同步到 claude.ai Project。
