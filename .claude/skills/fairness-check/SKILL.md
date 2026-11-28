---
name: fairness-check
description: Check that two or more SurroundNP arms/runs are comparable (only the arm field differs; same split hash, params, steps, search budget, aux-gradient ratio, B/C positive pixels). Use before merging any arm or comparing runs.
---
# fairness-check

1. 配置层：`python scripts/fairness_check.py conf/arm/*.yaml`。每个 arm 文件只能含允许的 arm 字段，不能有 defaults 或 @package。
2. run 层：`python scripts/fairness_check.py --runs results/runs/<A>.json results/runs/<X>.json`。逐项比较 split_hash、n_params、train_steps、n_search_trials、epochs、batch_size、backbone、eval_version、seed_list；aux_grad_ratio 应在 0.30 ± 0.05 内；B 与 C 的 boundary_pos_pixels 相对差 ≤ 1%。
3. 输出脚本给出的 PASS/FAIL 表。有任何 FAIL 就不能合并或比较，并在 handoff/ 写明原因。
4. 另外人工核对清单：增强、优化器、学习率调度一致；阈值和超参数都没有碰 test；搜索只在 val 上做。
