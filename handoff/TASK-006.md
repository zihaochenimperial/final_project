# TASK-006 · 概念滤波器模型 + Arm A + train.py
- ANCHOR 条款：A2
- 假设与门槛：G1
- 负责：implementer（分支 exp/a，worktree ../wt-a）
- 内容：按 EXPERIMENT_PLAN §5.1 实现 `src/warden/models/concept.py`、`src/warden/losses/region.py`、`scripts/train.py`（Hydra + W&B；启动时调用 verify_data；输出 results/runs/<id>.json）；辅助梯度按 30% 定标。
- 验收命令：`pytest -q tests/test_model.py tests/test_losses_region.py`；在 100 张图上做一次 smoke run
- 范围外：B/C/WARDEN 的损失
- 截止：2026-12-20
- 交接：EXPERIMENT_LOG 记一行；fairness-check 的 run 模式能读到 run json
