---
name: experiment-protocol
description: Turn one research question of this project into a frozen experiment protocol (arms, matched controls, metrics, thresholds, seeds, budget, pass/fail rules) and register it before any outcome is observed.
---

# 冻结实验协议

1. 从 `RESEARCH_ANCHOR.md` §2 选一个 RQ；一个协议只回答一个问题。
2. 复制 `research/experiments/TEMPLATE.md` 为 `EXP-<下一个编号>.md`，填满"冻结内容"。
3. 必查清单：
   - `R` / `R+B` / `R+E` 使用同一批图像、同一划分、同一容量、同一 epoch 数、同一调参次数；
   - `R+B` 与 `R+E` 的边缘像素预算可比（或者说明为什么不匹配）；
   - 阈值只来自 val；部件缺失样本单独报告误报率；
   - 主指标和防伤害指标在看到结果之前就写定；
   - 写明"无效运行"的判据（如训练发散、覆盖不足），无效不算失败也不算通过。
4. 在 `research/experiments/REGISTRY.md` 登记，状态写 `frozen`，然后 commit。
5. 协议冻结后要改，只能在文件末尾追加带日期的修订，并说明是在观察结果之前还是之后改的。
