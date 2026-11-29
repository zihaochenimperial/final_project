# TASK-011 · Phase 1 在 GPU 上运行（P0 / A / B / C）
- ANCHOR 条款：A2
- 假设与门槛：G1（01-17）
- 负责：runner（在 GPU 服务器上）
- 前置：TASK-001 的 MANIFEST 已提交；prereg-v1、eval-v1.0 两个 tag 已由你打好
- 步骤：按 `docs/GPU_RUNBOOK.md` §1–§3 执行
- 验收命令：`python scripts/fairness_check.py --runs results/runs/a_resnet18_s0_*.json results/runs/b_resnet18_s0_*.json results/runs/c_resnet18_s0_*.json` 输出 PASS
- 范围外：WARDEN / 对照臂（Phase 2）
