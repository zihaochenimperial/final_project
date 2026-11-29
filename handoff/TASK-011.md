# TASK-011 · Phase 1 在 GPU 上运行（P0 / A / B / C）
- ANCHOR 条款：A2
- 假设与门槛：G1（01-17）
- 负责：runner（在 GPU 服务器上）
- 前置：✅ MANIFEST、prereg-v1、eval-v1.0 均已完成（ADR-012、ADR-013）
- 步骤：按 `docs/GPU_RUNBOOK.md` §1–§3 执行
- 验收命令：`python scripts/fairness_check.py --runs results/runs/a_resnet18_s0_*.json results/runs/b_resnet18_s0_*.json results/runs/c_resnet18_s0_*.json` 输出 PASS
- 范围外：WARDEN / 对照臂（Phase 2）

## 进度（2026-11-29，本机 WSL2 + RTX 3070 Ti Laptop）
- ✅ 冻结标签 `eval-v1.0`、`prereg-v1` 已推送（→ 5bad732）
- ✅ `gpu_bootstrap.sh`：zip sha256、DATA MANIFEST、split hash 通过；PiDiNet 缓存 21098 张；pytest 全绿
- ✅ torch 换成 2.5.1+cu121（驱动 546.30 不支持 PyPI 默认的 cu132）；CUDA 上 pytest 全绿
- 🔧 修复：`CFAR._push` 在 CUDA AMP 下 fp16→fp32 dtype 不一致（只影响 warden 臂，CPU 冒烟测不出）
- ✅ 试跑 A/R18/1 epoch：每 epoch 约 106 s（4 个 worker），峰值显存 4.3 GB；见 `docs/GPU_RUNBOOK.md` §1b
- ✅ num_workers = 16（ADR-015）
- ✅ 断点恢复（训练每 epoch、搜索 sqlite）+ TensorBoard，默认开启（GPU_RUNBOOK §1c）
- ⏸ 待人决定：search.py 的 `--a_top1` 约束顺序；然后开跑
