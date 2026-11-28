# SurroundNP · RIVAL10 部件边界监督

把部件边界监督重新表述为"概念滤波器零假设的选择"：滤波器要区分的是部件与它紧邻的环带（中间留 guard band），而不是部件与远背景。

- 完整计划（定稿 v3）：[`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md)
- 当前阶段：[`PLAN.md`](PLAN.md) · 锚点：[`ANCHOR.md`](ANCHOR.md) · 预注册：[`PREREG.md`](PREREG.md) · 决策：[`DECISIONS.md`](DECISIONS.md)
- 智能体规则：[`CLAUDE.md`](CLAUDE.md)，强制层在 `.claude/settings.json`

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```
