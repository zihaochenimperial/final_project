# EXPERIMENT_LOG.md

> runner 每天回填；失败的 run 也要记。每行一个 run 组。结论列只写一句话，并链接 results/ 中的文件。

| 日期 | run 组 | 臂 | 数据/骨干 | seeds | git SHA | config hash | split hash | eval 版本 | W&B | 假设 | 结果 | 偏离预注册？ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 | smoke-cpu | p0 a b c c2 c3 c4 c5 d2 d3 warden | RIVAL10 / R18 随机初始化（不加载预训练） | 0 | 18bbf00 | 各异 | db8e0278 | eval-v1.0-pre | — | 无（只验证能跑通） | 全部臂 2–3 步跑通；辅助梯度比 = 0.30；B/C 正像素数相对差 0（results/smoke/，不进 git） | 否（非实验） |
