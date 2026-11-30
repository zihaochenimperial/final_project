# PAUSE 记录

## 2026-11-30T08:17Z · Screening 队列暂停（用户要求，经聊天端转达）
- 暂停时刻：2026-11-30 08:17 UTC；在第 13 个 epoch 的断点刚写完后停止（未丢进度）。
- 阶段：phase 2 搜索，s = 1 这一档的最后一个臂。
- 当前 run：`SCR_ibs_d6_neg_s0_x1`（IBS(6) + 外环负样本，seed 0，辅助缩放 s = 1）；断点 epoch 13 / step 3419，
  `checkpoints/resume/SCR_ibs_d6_neg_s0_x1/state.pt`（含模型、优化器、调度器、AMP scaler、损失缓冲、RNG）。
  数据顺序与增强只由 (seed, epoch) 决定（engine.epoch_seed），续跑看到的数据与不中断时相同。
- 已完成 10 个 run（均为 seed 0、s = 1）：a、a_budget、b、b_ignore_interior、c、c_prime、ibs_d0、ibs_d4、ibs_d6、ibs_ignore_interior。
- 累计 GPU：已完成 run 6.64 h + 当前 run 已用 0.29 h；不含已作废的两次存在头 sanity（约 1.2 h，见 ADR-026/027）。
- 停止的进程：队列 `scripts/screening_queue.py` 与训练 `scripts/train.py`（含数据 worker）；GPU 上无计算进程。
  保留：tmux 会话 `mirror`（镜像同步）、TensorBoard。
- 续跑：`bash scripts/run_screening.sh`（跳过已完成的 run，当前 run 从 epoch 13 继续；之后依次是 s = 0.5、s = 2 两档搜索、选择、seed 1–2 主矩阵）。
