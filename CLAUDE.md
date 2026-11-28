@AGENTS.md

# Claude Code 专属补充

- 每次会话开始：先读 `RESEARCH_ANCHOR.md` 和 `research/STATUS.md`；不确定下一步时用 `/research-resume` 技能。
- 本项目技能（`.claude/skills/`）：
  - `research-resume`：从真实状态恢复，选出下一步最小动作（路由器）
  - `lit-review`：文献核对 / 原创性检查
  - `experiment-protocol`：把一个 RQ 冻结成实验协议并登记
  - `run-experiment`：按冻结协议运行并留下凭证
  - `analyze-results`：分析真实结果，含负结果
  - `claim-review`：里程碑审计，决定继续、收窄还是转向
- 子智能体（`.claude/agents/`）：`literature-scout`（只读检索）、`result-auditor`（只读审计）。只在用户要求或任务确实可并行时使用。
- 长任务：用后台运行加 Monitor 等待，不要用 sleep 轮询。
- 云端容器重启会丢失未推送的工作：里程碑完成就 commit 并 push 到当前开发分支。
