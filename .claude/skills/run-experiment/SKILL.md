---
name: run-experiment
description: Execute a frozen experiment protocol of this project with real receipts (config, commit, seeds, raw logs, metrics) and register every attempt, including crashes and negative results.
---

# 按协议运行

1. 确认协议状态是 `frozen`，并且当前 commit 上 `pytest -q` 通过。
2. 先做便宜的检查：`python scripts/preflight.py`；如有需要，跑 1 个种子的短时冒烟。
3. 长时间运行用后台任务，结果写到 `runs/<EXP-ID>/<arm>/<seed>/`（不入库）；每次运行都保存 config、commit hash、manifest。
4. 小型汇总表放到 `results/<EXP-ID>/`（入库），并在协议的"运行记录"表里逐次登记，**包括崩溃和无效运行**。
5. 遇到相同错误时，修复次数要有上限；修改源码要记录，不能静默替换已登记的运行。
6. 缺数据或缺算力时，标记 `BLOCKED_DATA` 或 `AWAITING_HOST`，写清交接命令；**不得模拟成功**。
7. 更新 REGISTRY 的状态与结果路径，commit 并 push。
