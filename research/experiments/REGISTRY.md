# REGISTRY：实验总登记（只追加；每次尝试都登记，包括崩溃和负结果）

规则：
- 每个实验先在 `research/experiments/EXP-xxx.md` 写冻结协议（用 `TEMPLATE.md`），再登记，然后才运行。
- 证据等级：`smoke` / `dev` / `confirm`（定义见 AGENTS.md §1）。

| ID | 日期 | RQ | 问题（一句话） | 臂 | 种子 | 证据等级 | 状态 | 结果路径 | commit |
|---|---|---|---|---|---|---|---|---|---|
| — | — | — | （本题尚无实验） | — | — | — | — | — | — |

## 历史（FATE 时期，不属于本题）
| ID | 日期 | 内容 | 等级 | 结果 |
|---|---|---|---|---|
| FATE-smoke-1 | 2026-11-17 | 合成数据 6 臂自检与固定设置复核 | smoke | `results/early_diagnostics/` |
| FATE-smoke-2 | 2026-11-17 | 端到端运行测试 36 项 | smoke | commit `3dfd1cc` |
