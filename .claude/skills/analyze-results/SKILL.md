---
name: analyze-results
description: Analyze actual experiment outputs of this project against the frozen protocol, with matched controls, per-part and per-size breakdowns, paired seed uncertainty and explicit evidence tiers, including negative results.
---

# 分析真实结果

- 只用 `results/` 和 `runs/` 中真实存在的文件；每个数字都注明来源路径。
- 先检查有效性：覆盖率、训练是否发散、种子是否齐全。不满足的标为"无效"，单列报告。
- 主表：按臂（`R` / `R+B` / `R+E`）报告定位、识别、缺失误报率和 Top-1，给出以种子为配对单位的 bootstrap 95% CI。
- RQ2 的关键对比是 `R+B` 对 `R+E`，不是 `R+B` 对 `R`。
- 分层（RQ4）：按部件相对面积分箱、按边界质量分箱；分箱规则在协议里预先定好。
- 抑制诊断（RQ5）：匹配滤波器与活跃度匹配的对照滤波器的分类下降之差。
- 写成"某结论在某等级证据下成立 / 不成立 / 无法判断"。负结果照写，不换指标去找显著性。
- 图表交给 `data:create-viz` 或 `dataviz` 技能，图里标注种子数和 CI。
