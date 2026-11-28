---
paths:
  - "conf/arm/**"
  - "conf/loss/**"
  - "src/warden/losses/**"
  - "src/warden/models/**"
  - "scripts/train.py"
---
# 实验与公平性规则
- 各臂只允许 `arm` 组不同。arm yaml 里不得出现 `defaults`、`@package` 或非 arm 字段；跑 `python scripts/fairness_check.py conf/arm/*.yaml` 检查。
- 所有臂共用 `warden.data.regions` 的 I / O_{g,r} / B 几何定义。
- 新的损失必须带单元测试（合成玩具图上可验证的性质）。
- 每个 run 写 `results/runs/<run_id>.json`（字段见 train.py 的 docstring），并回填 EXPERIMENT_LOG.md 的格式：日期 | run 组 | 臂 | 数据/骨干 | seeds | git SHA | config hash | split hash | eval 版本 | W&B | 假设 | 结果 | 偏离预注册？
- 新增未预注册的臂一律标注 exploratory。
