# CLAUDE.md · WARDEN（RIVAL10 部件边界监督）

本仓库是唯一的真相来源。完整计划在 `docs/EXPERIMENT_PLAN.md`（定稿 v3）。本文件只写"建议"；"必须"由 `.claude/settings.json` 的 hook、权限和 CI 强制执行。

@PLAN.md

## 开工前（每个任务）
1. 读 `ANCHOR.md` §0（硬约束 A1–A7；SessionStart hook 也会注入）、`PLAN.md`，以及 `DECISIONS.md` 最后 20 行。
2. 找到或新建 `handoff/TASK-xxx.md`（模板：`handoff/TEMPLATE.md`）。**挂不上 ANCHOR 条款的任务不开工**，写进 `ideas/parking_lot.md`。
3. 一个会话只做一张任务卡。验收命令通过才算完成。

## 不可违反（hook / 权限 / CI 会拦）
- 不改 `ANCHOR.md`、`data/MANIFEST*`、`logs/TEST_ACCESS.log`。
- **已冻结**（tag 或 `FROZEN.json`，ADR-013/014）：不改 `PREREG.md`、`splits/`、`FROZEN.json`；没有 `.unlock/EVAL` 不改 `src/warden/eval/`、`conf/eval/`、`tests/golden/`。
- 不运行 `scripts/final_eval.py`（只有人能读测试集）。其他代码读到 test id 必须报错。
- 被 hook 拦下时：不要绕过（不用 sed/重定向改受保护文件），写进 `handoff/` 等人工处理。

## 实验规则
- 各臂只允许 `arm` 字段不同。合并前跑 fairness-check：`python scripts/fairness_check.py conf/arm/a.yaml conf/arm/<x>.yaml`。
- 阈值和超参数只在 val（FPR@95 阈值）/ calib（conformal）上确定。
- 每个 run 记录 git SHA、config hash、split hash、eval 版本，并回填 `EXPERIMENT_LOG.md`。
- 结论句必须链接 `results/` 中的具体文件；未经人工对照原始日志确认的结论不写进 `paper/`。
- 论文数字只能来自 `scripts/make_tables.py` 生成的 `paper/tables/*.tex`。
- 快速试错只在 `vibe/IDEA-xxx` 分支做，结果不进主表；晋升必须写 ADR。

## 常用命令
```bash
uv venv && uv pip install -e ".[dev]"     # 环境（torch 等训练依赖见 pyproject 的 train extra）
pytest -q                                  # 全部测试（含 tests/golden 金标准）
python scripts/manifest.py eval --check    # 校验 EVAL_MANIFEST
python scripts/verify_data.py              # 校验原始数据 MANIFEST（训练入口会自动调用）
python scripts/make_splits.py --help       # 生成切分（冻结前）
python scripts/audit_masks.py --help       # Phase 0 数据审计
python scripts/prereg_guard.py --base origin/main   # 本地跑 prereg-guard
```

## 目录速查
- `src/warden/eval/` 指标（冻结）· `src/warden/conformal/` 阈值 · `src/warden/data/` SDF/环带/切分/质量 · `src/warden/theory/` 偏转与 cos²θ · `src/warden/losses/`、`src/warden/models/` 训练代码
- `conf/` Hydra（arm/ loss/ model/ data/ eval/ experiment/ seeds.yaml search.yaml）
- `handoff/` 任务卡 · `ideas/` 想法流水线 · `docs/lit/NOVELTY_LOG.md` 查新

## Git 流程（ADR-007）
- 默认：工作在开发分支提交后，**直接合并到 `main` 并推送**（fast-forward 优先，否则 `git merge --no-ff`），不另开 PR。合并前本地必须通过 `pytest -q`、fairness-check 和 `python scripts/prereg_guard.py --base origin/main`。
- 冻结动作（打 tag、写 MANIFEST）由人执行，或在用户明确授权后执行并写 ADR（MANIFEST v1 见 ADR-012；G0、prereg-v1、eval-v1.0 见 ADR-013）。

## 写作与交接
- 不确定时写入 `handoff/`，不要猜。
- 每周五：drift-check skill → 周报（本周任务卡、关键数字链接、新增 ADR），由人同步到 claude.ai Project。
- 记录决策用 ADR 格式追加到 `DECISIONS.md`。
