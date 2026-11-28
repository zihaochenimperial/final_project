# AGENTS.md：所有智能体（Claude Code / Codex / Cursor / 人）的共同工作守则

本文件是跨工具的通用约定（AGENTS.md 格式）。Claude Code 通过 `CLAUDE.md` 中的 `@AGENTS.md` 读取本文件。

## 0. 开工前必读（按顺序）
1. `RESEARCH_ANCHOR.md`：研究定义。§1 原文不可改，其余部分只能通过 §6 追加修订来改。
2. `research/STATUS.md`：当前阶段、下一步、阻塞项。
3. `research/DECISIONS.md`：已做出的决定。不要重新争论已定事项，除非有新证据，并在那里追加记录。
4. 任务相关时再读 `research/experiments/REGISTRY.md` 和 `research/LOG.md` 的最近条目。

## 1. 研究纪律（硬规则）
- **每个动作都要能追溯到锚点**：说明它服务于哪个 RQ（RESEARCH_ANCHOR §2）。服务不了任何 RQ 的工作先停下，问人。
- **先冻结，再观察**：真实训练前，验收单（问题、对照臂、主指标、阈值、种子、预算、通过/失败条件）写入 `research/experiments/`，并在 REGISTRY 登记。看到结果之后不得改阈值、换部件子集、换填充来挽救结论。
- **对照必须匹配**：`R` / `R+B` / `R+E` 使用同一批图像、同一划分、同一容量、同一训练预算、同一调参次数。
- **不编造结果**：没跑过的就写"未运行"。合成数据、单种子、冒烟测试的输出只能叫"管线检查"，不叫结果。负结果、崩溃、无效运行都要原样登记。
- **阈值与超参只在 train/val 上定**；test 只用于最终报告。
- **证据分级**：每个结论标注 `smoke`（管线检查）、`dev`（val 上的开发证据）或 `confirm`（冻结协议下的 test，≥3 种子 + CI）。

## 2. 仓库地图
```
RESEARCH_ANCHOR.md     研究锚点（唯一的研究定义）
AGENTS.md / CLAUDE.md  智能体守则
research/              活的研究状态（跨会话、跨智能体的交接面）
  STATUS.md            当前阶段 / 下一步 / 阻塞（每个里程碑都要更新）
  LOG.md               按日期追加的工作日志（只追加）
  DECISIONS.md         决策记录（ADR 简版，只追加）
  experiments/         每个实验一份冻结协议 + REGISTRY.md 总登记
  literature/          文献卡片与对比表
fatecnn/               现有 PyTorch 包（FATE 时期构建；数据接口、评估器、统计可复用）
configs/ scripts/ tests/ hpc/   配置、命令行脚本、测试、HPC 模板
docs/                  FATE 时期文档（历史参考，不约束本题，见 docs/README.md）
results/               小型结果表与诊断（大文件和 ckpt 不入库）
.claude/skills/        本项目的 Claude Code 技能
.claude/agents/        本项目的子智能体定义
```
包名 `fatecnn` 暂不改，是否改名见 `research/DECISIONS.md` 的待定项。

## 3. 常用命令
```bash
pip install -e . pytest
pytest -q                                  # 单元测试
python scripts/preflight.py                # 训练前检查
python scripts/runtest.py --budget-min 10  # 端到端冒烟测试（合成数据）
python -m fatecnn.train --config configs/synthetic.yaml
```
数据路径通过环境变量 `FATE_DATA` 指定（见 `docs/05_unified_protocol.md`）。`data/` 和 `runs/` 不入库。

## 4. 多智能体协作约定
- **单一事实来源**：研究状态只写在 `research/` 下。不在聊天里留下唯一一份结论。
- **一人一文件区**：并行工作时，每个智能体在自己的分支或 git worktree 中工作，只改分配给自己的文件。`RESEARCH_ANCHOR.md`、`research/DECISIONS.md`、`research/experiments/REGISTRY.md` 只追加，不改写。
- **交接格式**（写进 `research/LOG.md`）：日期 · 角色/会话 · 做了什么 · 证据路径（commit、结果文件）· 没做完什么 · 建议的下一步。
- **角色分工**（可由同一会话依次扮演，不必并行开多个）：
  - *文献*：核对先行工作与可比方法，写 `research/literature/`。
  - *协议*：把 RQ 变成冻结的实验协议。
  - *实现*：小步修改代码 + 测试；每次改动跑 `pytest -q`。
  - *运行*：按协议执行，登记 REGISTRY，原始输出入 `results/`。
  - *审计*：对照锚点和协议检查结论是否被证据支持，可以否决结论。
- **提交**：小而原子的 commit，消息说明服务哪个 RQ / 哪个实验 ID。不要 force-push 别人的分支。

## 5. 报告风格
对用户用中文，先给结论，再给证据和限制。数字必须带出处（文件路径或 commit）。
