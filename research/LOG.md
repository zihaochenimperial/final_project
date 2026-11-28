# LOG：工作日志（只追加；最新在下）

格式：`## 日期 · 角色/会话` → 做了什么 / 证据 / 未完成 / 下一步

## 2026-11-17 · 会话「NullPart-CNN 部件可解释性选题」（FATE 时期，历史）
- 构建 FATE-CNN：LCMV 零陷读出 + 反事实遮挡沉默损失；6 个对照臂；成对干预评估器；冻结验收单 `docs/07_acceptance.md`。
- 合成数据自检：在 distinct/redundant 构造下 LCMV 训练中失效（秩亏），**没有任何证据支持 FATE**；端到端冒烟测试 36 项通过（commit `3dfd1cc`）。
- 未做：任何真实数据训练；RIVAL10/CUB 数据获取。
- 证据：`docs/06_pre_training_findings.md`、`results/early_diagnostics/`、`results/small_part_vanish.md`。

## 2026-11-27 · 会话「Boundary-aware CNN part supervision」
- 导师给出正式题目 *Interpretable CNNs: Learning Object-Part Selective Filters with Boundary Supervision*，写入 `RESEARCH_ANCHOR.md`（§1 原文锁定）。
- 把 FATE 分支快进合并到当前开发分支，保留代码作为可复用资产；FATE 文档降为历史参考（`docs/README.md`）。
- 建立 `AGENTS.md`/`CLAUDE.md`、`research/` 状态目录、项目技能与子智能体。
- 下一步：见 `research/STATUS.md`。

## 2026-11-28 · 会话「Boundary-aware CNN part supervision」· 深度调研
- 5 路调研（可解释部件滤波器文献、边界监督、RIVAL10 与基线、新机制与数学、投稿与评估规范）+ 综合报告。
- 证据：`research_notes/边界监督 部件滤波器 研究路线/`（5 份笔记）、`reports/边界监督 部件滤波器 研究路线.md`（22 个候选方法、优先级、P0–P7 路线、基线表、投稿时间线）。
- 局限：本会话 arXiv/CVF/OpenReview 不可达，大量公式标为 [M]（凭记忆），使用前需 `lit-review` 对照原文；CCF 第七版信息为二手。
- 未做：任何实验；报告中的建议尚未写入 DECISIONS（需导师确认后再定）。
- 下一步：P0 数据审计（RIVAL10 下载与适用性检查）→ P1 零训练诊断（外环 d′_ring 等）。
