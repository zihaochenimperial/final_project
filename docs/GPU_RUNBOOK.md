# GPU 服务器运行手册（租用 GPU）

> 原则：仓库是唯一的真相来源。GPU 服务器只负责"跑"，结论和小文件通过 git 回到 `main`（ADR-007），大文件（checkpoint）留在服务器或存成 W&B artifact。
> 本地（这台开发机/云端会话）负责写代码、审计、分析和写作；所有不需要 GPU 的 Phase 0 工作已经在本地完成（见 PLAN.md）。

## 0. 租卡前你要准备的
- 冻结动作（只能由你做，智能体被禁止）：
  1. 在本地已下载的数据上生成并提交数据哈希清单：`python scripts/manifest.py data --root data/raw/rival10`，然后 `git add data/MANIFEST_rival10_v1.sha256 && git commit`
  2. 在 `DECISIONS.md` 签 G0（`docs/data_audit.md` §7），并决定 stride 问题（§4 第 2 点）
  3. 把 `results/prereg/theta_table.md` 抄进 PREREG §5，确认部件列表、等价界，打 tag `prereg-v1`、上传 OSF
  4. 审完 TASK-005 的交叉核对结论后，打 tag `eval-v1.0`，运行 `scripts/freeze.sh`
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
