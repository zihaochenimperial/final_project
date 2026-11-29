# IDEA-005 · 方向 pilot：完整 WARDEN 对只用 mask 的 A，在不调参时有没有初步信号
- 状态：**冻结**（本文件、`ideas/IDEA-005/run.sh`、`ideas/IDEA-005/analyze.py` 以推送到 `origin/vibe/IDEA-005` 的首个提交为准，开跑后不改）
- 性质：exploratory；只读 val；不进主表、不写进 paper/；不用于调参或修改 PREREG
- 观察到的现象：按原计划，WARDEN 对 A 的第一次比较要到 Phase 1（约 39 h）+ Phase 2 的一部分之后才出现。
- 一句话机制：在 A（CE + Dice + 存在 BCE）上加"部件内部 vs 留 guard band 的环带"的 Fisher 偏转项 L_SNR 与训练期 CFAR 阈值项 L_CFAR，看三个主指标是否改善。
- ANCHOR 条款：A2（三臂忠实于原题，B 对 A）、A5（边界 / 环带监督与 region 监督的交互）；顺带 A6（部件尺寸）
- 最近邻工作与区别：见 docs/EXPERIMENT_PLAN.md §4（PPC loss 等）；本 pilot 不含"只用环带当负样本"和"照搬 PPC"两个对照，因此**不能**区分增益来自环带还是来自统计项。
- 用户批准：2026-11-29（对话中确认 2 seeds × 30 epoch、A/B/WARDEN、不含只用环带的对照、worker 16、其他参数由智能体定并冻结）。计算超过模板的 3 次上限，已获用户批准。

## 冻结参数
| 项 | 值 |
|---|---|
| 臂 | a、b、warden（`conf/arm/*.yaml` 原样，不改） |
| 骨干 | model=r18（resnet18.a1_in1k，stride 16） |
| 种子 | 0、1 |
| 训练 | `conf/config.yaml` 默认：30 epoch、batch 64、SGD、cosine、AMP、lr_backbone 1e-3、lr_head 1e-2、wd 1e-4、shared_scale 1.0（不搜索） |
| 数据 | num_workers 16（ADR-015）、verify_data=full、split rival10_v1 |
| 顺序 | a_s0 → b_s0 → warden_s0 → a_s1 → b_s1 → warden_s1 |
| 输出 | `results/vibe/IDEA-005/runs/`；TensorBoard `tb/PILOT5_*`；checkpoint `checkpoints/`（不进 git） |
| 断点 | 默认开启；`bash ideas/IDEA-005/run.sh` 可随时重跑续上 |
| 中止 | 任一 run 非零退出、训练损失出现 NaN/inf、单次超过 45 min（1.5 × 实测 30 min）→ 停止整个队列，写 handoff |

## 冻结判断规则（`analyze.py` 实现）
改善量（正 = WARDEN 更好）：ΔSL = SL_A − SL_W，ΔAP = AP_W − AP_A，ΔFPR = FPR95_A − FPR95_W（val，部件宏平均，9 个 G0 部件）。
- 🟢 有信号：两个种子都满足"3 个改善量中 ≥ 2 个 > 0"，且两种子平均 ΔSL ≥ 0.02（PREREG δ_SL）
- 🔴 预警：两个种子都满足"ΔSL ≤ 0 且 3 个改善量中 > 0 的不足 2 个"
- 🟡 不确定：其他情况
- 判读：🟢 → 按计划进 Phase 1；🔴 → 停下，与导师讨论（不改 PREREG）；🟡 → 按原计划，不调整

## 只描述、不参与判断
- B 对 A 的三个改善量，与等价界（SL 0.02、AP 0.02、FPR 0.03）对比
- top-1：WARDEN − A 是否 ≥ −0.5pp
- 每部件 ΔSL（两种子均值）与事前预测分（results/prereg/theta_table.csv 的 pred_score）的 Spearman ρ（9 个部件）
- s_p < 2 的部件的 ΔSL
- 同臂两种子之间的差（种子噪声的第一次估计）

- 规则结果（2026-11-29 16:58，analyze.py 自动生成）：**YELLOW（不确定）**，见 `results/vibe/IDEA-005/verdict.md`、`verdict.json`
  - WARDEN − A：ΔSL +0.0074 / −0.0020（均值 +0.0027 < 0.02）；ΔAP +0.041 / +0.050；ΔFPR +0.009 / +0.003；top-1 +0.05pp
  - B − A（描述）：ΔSL −0.077 / −0.059（泄漏变大）；ΔAP +0.075 / +0.066；ΔFPR +0.073 / +0.056；三项都超出等价界
  - 每部件 ΔSL 与事前预测分 Spearman ρ = +0.07（p = 0.86，n = 9）
  - 同臂两种子 SL 差：A 0.036、B 0.054、WARDEN 0.026（大于 δ_SL = 0.02）
  - 所有臂 FPR95（val）≈ 0.78–0.86，待核查
- 判决：待人 / red-team（按规则 YELLOW → 按原计划推进，不调整）

## 进度（运行记录，非规则改动）
- 2026-11-29 05:58 按用户要求暂停：a_s0 ✅（31.6 min）、b_s0 ✅（36.4 min）已完成；warden_s0 停在 epoch 22/30（断点 `checkpoints/resume/PILOT5_warden_r18_s0/state.pt`）；a_s1、b_s1、warden_s1 未开始。
- 2026-11-29 15:04 续跑；warden_s0 从 epoch 22 / step 5786 接上；16:58 全部完成（QUEUE_EXIT=0）
- 续跑命令（已用过）：`mkdir -p results/vibe/IDEA-005/logs && export WARDEN_DATA_ROOT=$HOME/data/rival10/RIVAL10 && bash ideas/IDEA-005/run.sh >> results/vibe/IDEA-005/logs/queue.log 2>&1`
