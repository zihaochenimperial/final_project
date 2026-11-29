# GPU 服务器运行手册（租用 GPU）

> 原则：仓库是唯一的真相来源。GPU 服务器只负责"跑"，结论和小文件通过 git 回到 `main`（ADR-007），大文件（checkpoint）留在服务器或存成 W&B artifact。
> 本地（这台开发机/云端会话）负责写代码、审计、分析和写作；所有不需要 GPU 的 Phase 0 工作已经在本地完成（见 PLAN.md）。

## 0. 租卡前你要准备的
- 冻结动作（只能由你做，智能体被禁止）：
  1. 数据哈希清单：✅ 已提交（ADR-012），部署脚本会直接用它校验服务器上的数据
  2. ✅ G0、PREREG、eval 已冻结（ADR-013，tag `prereg-v1` / `eval-v1.0`）；把 PREREG 上传 OSF 仍需你本人
  3. 服务器初始化后运行 `scripts/freeze.sh`，把冻结文件设为只读
- W&B：建 project `warden`，在服务器上 `export WANDB_API_KEY=...`（不要写进仓库）
- 显卡：A100 40GB 或同级。R18 一次 30 epoch 约 5–10 分钟，R50 约 10–15 分钟（Phase 1 实测后更新）

## 1. 服务器初始化（约 20 分钟）
```bash
git clone https://github.com/zihaochenimperial/final_project.git warden && cd warden
```
```bash
export WARDEN_DATA_ROOT=/data/rival10/RIVAL10 && bash scripts/gpu_bootstrap.sh
```
脚本会依次完成：安装依赖、下载 Box 上的 rival10.zip 并校验 sha256（`91d5ac02…79ad8`）、只读解压、校验 MANIFEST 与切分哈希、生成 PiDiNet 边缘缓存、跑全部测试。
如果需要在服务器上用 Claude Code，还要装 `jq`（hook 依赖），并在仓库根目录启动。

## 1b. 实测：本机 WSL2 + RTX 3070 Ti Laptop（8 GB），2026-11-29（试跑，不进结果）
- 环境：Ubuntu 22.04 / WSL2，驱动 546.30（最高 CUDA 12.3），20 核 CPU，15 GB 内存。
- **驱动 < 580 时**，PyPI 默认装的 torch（2.15+cu132）会 `CUDA False`。bootstrap 之后执行：
  `uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu121 --reinstall-package torch --reinstall-package torchvision`
  （→ torch 2.5.1+cu121，torchvision 0.20.1+cu121；重跑 `pytest -q` 全绿）
- bootstrap 耗时约 30 分钟，其中 PiDiNet 缓存（CPU，21098 张）约 25 分钟。
- 试跑 `arm=a model=r18 seed=0 train.epochs=1`（263 步，batch 64，AMP）：

| 项 | num_workers=4（默认） | num_workers=12 | num_workers=16 |
|---|---|---|---|
| 每步 | 0.40 s | 0.25 s | 0.23 s |
| 每个 epoch（训练） | ≈106 s | ≈66 s | ≈60 s |
| 启动（verify_data full + 校准）/ 结尾 val | 13 s / 13 s | 同左 | 同左 |
| 峰值显存（nvidia-smi 整卡，空闲基线 1.1 GB） | 4.3 GB / 8 GB | — | — |
| 30 epoch 一次 run（推算） | ≈53 min | ≈34 min | ≈30 min |

- 默认 4 个 worker 时 GPU 利用率约 19%：瓶颈在 CPU 数据管线（mask/SDF/环带实时计算），不在显卡。
- worker 数只测了 A 臂；B（边界环带）、C（边缘图读取）、P0（无辅助损失）的每步耗时以各自首个 run 为准。

## 2. 每次跑实验的固定格式
```bash
.venv/bin/python scripts/train.py arm=<arm> model=<r18|r50> seed=<s> phase=<n> wandb.mode=online data.edge_dir=cache/pidinet/table5_80860ac267
```
- 每个 run 自动写 `results/runs/<run_id>.json`（git SHA、config hash、split hash、eval 版本、λ、辅助梯度比、val 指标）
- 用 `python scripts/fairness_check.py --runs results/runs/a_*.json results/runs/<arm>_*.json` 检查可比性
- 回填 `EXPERIMENT_LOG.md`，然后提交 `results/runs/*.json` 并按 ADR-007 合并到 main 推送

## 3. Phase 1（12-21 → 01-17，G1）
```bash
for arm in p0 a b c; do .venv/bin/python scripts/search.py arm=$arm model=r18 phase=1 wandb.mode=online; done
```
把每臂的 `results/search/<arm>_resnet18.json` 中的 best_params 写进 `conf/arm/`（只能改 arm 级参数），然后：
```bash
.venv/bin/python scripts/train.py -m arm=p0,a,b,c model=r18 seed=0,1,2 phase=1 wandb.mode=online
```
```bash
.venv/bin/python scripts/train.py -m arm=a,b model=r18_scratch seed=0 phase=1 wandb.mode=online
```
G1 检查：A 的 top-1 与 P0 相差 ≤ 1pp；A 的 SL 低于 P0 的 Grad-CAM SL；fairness-check 全部 PASS。由你在 DECISIONS.md 签字。

## 4. 测试集
只有你本人能运行，且主表每臂一次：
```bash
python scripts/final_eval.py --confirm-test --run-id <id> --arm <arm>
```
评估驱动仍是 TODO（TASK-010），在 G1 之前实现。

## 5. 结束租用前
- 推送 `results/` 和 `EXPERIMENT_LOG.md`；checkpoint 上传为 W&B artifact，或打包下载
- 不要把 `data/raw/`、`cache/`、`checkpoints/` 提交进 git（`.gitignore` 已经排除）
- RIVAL10 的许可只允许研究用途、单份拷贝、不得转交第三方：服务器到期前删除数据
