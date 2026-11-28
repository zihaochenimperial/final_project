# ANCHOR.md · v1

> 只追加。§0 与 §1 的修改需要人工先创建 `.unlock/ANCHOR`，否则 hook 会拦截智能体。
> 三份副本（本仓库、claude.ai Project、你的本地）每月 1 日核对哈希，不一致时以定稿版覆盖。

## 0. 硬约束（SessionStart hook 注入；保持 7 行）

<!-- HARD-CONSTRAINTS:BEGIN -->
A1 主数据 RIVAL10；模型是带部件概念滤波器的 CNN（ResNet）。
A2 三臂必跑且忠实于原题：A region-only / B +part boundary / C +generic image edge。
A3 同时评估部件定位与部件识别。
A4 评估部件缺席时的误报。
A5 分析边界监督与 region 监督的交互。
A6 分析部件尺寸与边界质量的影响。
A7 报告分类代价与抑制诊断（模型是否真的依赖该部件）。
<!-- HARD-CONSTRAINTS:END -->

> ⚠️ 状态：§0 是根据实验计划中的 ANCHOR 引用**重建**的，尚未与 claude.ai Project 中的 ANCHOR.md v1 逐字核对。核对并粘贴 §1 由人工完成，之后才能签 Phase 0。

## 1. 导师原题（原文，不得修改）

<!-- PASTE-ADVISOR-ORIGINAL-HERE：从 claude.ai Project 的 ANCHOR.md v1 逐字复制 §1 -->
（待粘贴）

## 2. 追加记录

| 日期 | 变更 | 导师确认 | ADR |
|---|---|---|---|
| 2026-11-28 | 建立仓库副本；§0 按计划重建 | 未确认 | ADR-003 |
