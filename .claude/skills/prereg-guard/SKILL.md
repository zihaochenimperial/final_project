---
name: prereg-guard
description: Check whether the current branch touches PREREG-locked or frozen paths (ANCHOR, PREREG, splits, eval, manifests) and require an ADR in DECISIONS.md if so.
---
# prereg-guard

1. `python scripts/prereg_guard.py --base origin/main`（CI 在每个 PR 上也会跑）。
2. 如果 FAIL：不要撤销别人的改动，也不要绕过检查。在 DECISIONS.md 追加一条 ADR 草稿（背景、选项、决定、后果、证据），并请人签字。
3. 如果改动涉及主指标、假设或事前预测：提醒用户，这只能在下一阶段开始前修订 PREREG 并留痕，或者在论文中标为 exploratory。
