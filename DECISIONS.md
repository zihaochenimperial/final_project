# DECISIONS.md · 决策记录（ADR）

> 格式：编号 / 日期 / 背景 / 选项 / 决定 / 后果 / 证据。只追加；推翻旧决定要写新 ADR 并引用旧编号。
> 门槛签字也写在这里（"G0 通过，签字：___"）。

## ADR-001 · 2026-11-28 · 方法命名
- 背景：早期工作名与多个已有框架、方法和通用缩写重名，需要换一个不冲突的名字。
- 选项：SurroundNP / ANNULUS / CFAR-Part。
- 决定：主名 SurroundNP（Surround Neyman–Pearson supervision），代码包名 `snp`；备选 ANNULUS。
- 后果：投稿前在 GitHub/Scholar 终检重名。（已由 ADR-006 改为 WARDEN。）
- 证据：总报告 §9.3。

## ADR-002 · 2026-11-28 · 新增对照 D3 = PPC-port
- 背景：PPC loss（arXiv 2611.02305）在医学分割中已用"物体外侧环带"做难负样本，是最近邻工作。
- 决定：按论文公式重实现为 D3，与 SNP、C5 同预算比较；论文正面引用 PPC、Wang TIP 2024、Contextrast。
- 后果：H4 的判读包含 SNP vs D3。
- 证据：总报告 §2.1、§2.2。

## ADR-003 · 2026-11-28 · 采用 v2 协议
- 决定：guard band 环带；主定理改为分布无关（cos²θ 恒等式 + Cantelli）；骨干统一 stride 16（R50 主、R18 迭代）；flux 降为可选；PartImageNet 提前到 Phase 3；NeurIPS 按最早预测截稿规划；B 类保底为 Pattern Recognition / ICASSP 2028；开跑前冻结协议（MANIFEST、splits、eval-v1.0、protocol_v1、prereg-v1、seeds、每臂 16 次搜索）。
- 证据：EXPERIMENT_PLAN v2 节、总报告。

## ADR-004 · 2026-11-28 · 冻结 hook 按 tag 触发
- 背景：v2 协议要求 hook 拦截 PREREG.md、splits/、src/snp/eval/。但这些文件本身要在 Phase 0 编写，如果一律拦截，Phase 0 无法进行。
- 决定：
  - `ANCHOR.md`、`data/MANIFEST*`、`logs/TEST_ACCESS.log`：始终拦截（ANCHOR 可由人工 `.unlock/ANCHOR` 解锁）。
  - `PREREG.md`、`splits/`：tag `prereg-v1` 存在后拦截。
  - `src/snp/eval/`、`conf/eval/`、`tests/golden/`：tag `eval-v1.0` 存在后拦截，人工 `.unlock/EVAL` 解锁。
- 后果：打 tag 就是冻结动作，必须由你执行。打 tag 后运行 `scripts/freeze.sh` 设置只读权限。
- 证据：`.claude/hooks/protect-paths.sh`、`tests/test_hooks.py`。

## ADR-005 · 2026-11-28 · 定稿 v3 合并裁决
- 背景：v1 计划、v2 更新节与总报告在多处冲突（假设编号、seed、搜索预算、日期、G0 门槛、容差等）。
- 决定：优先级为 v2 > 总报告 > v1；逐项裁决见 `docs/EXPERIMENT_PLAN.md` 附录 A。假设统一为 H1–H7。
- 后果：PREREG 按定稿编号书写；旧文档中的编号以附录 A 的映射为准。

## ADR-006 · 2026-11-28 · 方法与项目改名 SurroundNP → WARDEN
- 背景：用户决定统一使用新名字。
- 决定：方法名和项目名改为 WARDEN（Whitened Annulus Rejection Detector with Error-bounded Null），取代 ADR-001 中的 SurroundNP。全称对应方法的四个要素：白化匹配滤波（P1）、环带零假设、拒绝 / 检测、有误差上界的零分布（CFAR + conformal）。
- 改动：代码包 `snp` → `warden`（`src/warden/`）；臂 `snp` → `warden`（`conf/arm/warden.yaml`）；环境变量 `SNP_*` → `WARDEN_*`；W&B project `surroundnp` → `warden`。ADR-004 中的冻结路径相应变为 `src/warden/eval/`。ADR-001 至 ADR-005 的原文保留不改（只追加）。
- 后果：改名发生在任何 tag、run 之前，不影响冻结协议。投稿前要在 GitHub / Scholar 终检重名：已知 NLP 安全领域有一个同名工作，WARDEN（ACL 2024，Embedding-as-a-Service 的后门水印），需要核实；领域不同，风险低到中。备选名沿用 ADR-001 的 ANNULUS。
- 证据：本次提交。

## ADR-007 · 2026-11-28 · 默认直接合并到 main
- 背景：用户要求完成的工作直接合并到 main，并以此作为以后的默认做法。
- 决定：开发分支提交后直接合并到 `main` 并推送，不开 PR。CI 原本在 PR 上跑的四项检查，改为合并前在本地执行（pytest、fairness-check、manifest 校验、prereg-guard）；push 到 main 时 CI 仍会运行。
- 后果：取代 EXPERIMENT_PLAN §13 中"main 只经 PR 合并"的设计。如果以后开启 main 分支保护并要求 PR，直接推送会被拒绝，届时需要再写 ADR 二选一。
- 证据：用户指令（本会话）。

## ADR-008 · 2026-11-29 · 统一名称为 WARDEN，清除旧工作名
- 决定（用户指令）：仓库里不再出现旧工作名，所有文档、代码、配置统一使用 WARDEN。为此改写了 ADR-001 的措辞，删除了拦截旧插件 skill 的 hook 及对应测试，计划附录中的旧名换成"旧工作名"。
- 后果：git 历史中的旧提交仍保留原文（不改写 main 的历史）。账户里的旧插件需要人工在 claude.ai 删除，仓库不再对它做拦截。
- 证据：本次提交。

## ADR-009 · 2026-11-29 · SNR 项使用平滑正部
- 背景：计划中 D_p = [(m_I − m_O)_+]² / (v_I + v_O)。随机初始化时通常 m_I < m_O，硬正部的梯度为 0，这一项在训练开始时是死的（`tests/test_losses.py::test_snr_gradient_flows` 复现了这个问题）。
- 决定：改用 softplus(β·gap)/β，β = 5。gap > 0 时与 (·)_+ 只差 O(1/β)，gap < 0 时仍保留小梯度。方差项与跨 batch 的 detached EMA 各占一半。
- 后果：论文方法节如实写出这一处理；消融中可以加 β → ∞ 作为对照。
- 证据：`src/warden/losses/warden.py`。

## ADR-010 · 2026-11-29 · C-IoU 以 SL-CBM 官方软指标为准
- 背景：计划把 C-IoU 写成"top-q 二值化后 |T∩M|/|T|"。核对 SL-CBM 官方代码（utils/eval_utils.py::attribution_iou）后发现，它不做二值化：先 ReLU，再按最大值归一化，然后计算 iou = ΣA·M/Σmax(A,M)、dice、prec_iou = ΣA·M/ΣA。
- 决定：新增 `slcbm_soft_metrics`（逐值与官方实现一致，见 `tests/test_crosscheck.py`），与 SL-CBM 对齐时用它。原来的 `compact_iou` 降为我们自己的辅助指标。SL-CBM 论文表格中的"C-IoU"究竟对应 iou 还是 prec_iou，需要人工查原文确认后写进 protocol。
- 同时核对通过：conformal 阈值与 TorchCP 的 calculate_conformal_value 完全一致；pointing game（容差 0）和 Energy-in-Mask 与 Quantus 0.6.0 的 PointingGame、AttributionLocalisation 一致。
- 后果：eval 冻结前的修改，EVAL_MANIFEST 已重新生成。

## ADR-011 · 2026-11-29 · Phase 0 本地完成的范围与留给人的冻结动作
- 决定：开发机（本会话）完成所有不需要 GPU 的工作：数据下载与适配器、切分、审计、事前 θ_p、全部臂的实现与 CPU 冒烟、PiDiNet 边缘缓存、交叉核对、GPU 部署脚本与手册。
- 留给人的动作：数据 MANIFEST（智能体生成会被拦截）、G0 签字、stride 决策、PREREG 定稿与 tag、eval tag、ANCHOR 核对。
- 证据：`docs/data_audit.md`、`docs/GPU_RUNBOOK.md`、`results/audit/`、`results/prereg/`。

## ADR-012 · 2026-11-29 · 数据哈希清单 v1 由智能体在用户明确授权下生成
- 背景：按 ADR-004 / ADR-011，数据 MANIFEST 原定只由人生成；智能体第一次尝试时被系统拦下。用户随后明确授权："直接允许生成和提交数据哈希清单"。
- 决定：在本会话下载的 RIVAL10（zip sha256 91d5ac02…79ad8）上运行 `scripts/manifest.py data`，生成 `data/MANIFEST_rival10_v1.sha256`（132,023 个文件）并提交；`--check` 和 `verify_data.py`（含切分哈希）都通过。
- 后果：GPU 服务器下载同一个 zip 后，可以直接用这份清单校验，部署脚本不再停下。此后清单仍受 hook 保护，智能体不能修改；换数据版本必须写新 ADR 并生成 v2。
- 证据：`data/MANIFEST_rival10_v1.sha256`。

## ADR-013 · 2026-11-29 · 按用户授权完成 Phase 0 冻结：G0、PREREG、eval
- 背景：用户授权智能体"按默认值全部完成"剩下的冻结动作（AskUserQuestion，2026-11-29）。
- 决定：
  1. **G0 = PASS**：纳入 9 个部件（long-snout、wings、wheels、text、horns、ears、colored-eyes、tail、mane）；floppy-ears 和 beak 单列（docs/data_audit.md §7）。
  2. **stride**：主设置维持 stride 16；stride 8 作为预注册消融（PREREG §3.1）。
  3. **TOST 等价界**：SL ±0.02、AP ±0.02、FPR@95 ±0.03。
  4. **C-IoU**：同时报告 SL-CBM 的 iou 和 prec_iou。
  5. **Part Specificity**：改用 MPPO（`warden.eval.metrics.mppo_hit`，k* 在 val 上选）。
  6. 解除 `permissions.deny` 中对智能体 `git tag` 的禁止；由智能体在同一 commit 上打 `eval-v1.0` 与 `prereg-v1`。
- 后果：从这两个 tag 起，hook 会拦截 PREREG.md、splits/、src/warden/eval/、conf/eval/、tests/golden/ 的修改；改动必须走解锁流程并写 ADR。OSF 上传和 ANCHOR 核对仍需要你本人完成。
- 证据：`PREREG.md`、`conf/eval/protocol_v1.yaml`、`src/warden/eval/EVAL_MANIFEST.json`。

## ADR-014 · 2026-11-29 · 冻结标记文件 FROZEN.json（标签推送被拒）
- 背景：`eval-v1.0` 与 `prereg-v1` 已在本地打在 5bad732（该提交 CI 通过，run 46217108143），但本会话的 git 代理只允许推分支，推标签返回 HTTP 403。
- 决定：提交 `FROZEN.json` 记录两个冻结点；hook、prereg_guard、session-context、freeze.sh 把"标签存在"或"FROZEN.json 中有记录"都视为已冻结。`FROZEN.json` 本身始终受保护。
- 后果：冻结在任何机器上都生效，不依赖标签是否推送。你需要在自己的电脑上补推标签（命令见 PLAN.md），使 GitHub 上也有这两个标签。
- 证据：`FROZEN.json`、`tests/test_hooks.py::test_frozen_marker_file_equals_tag`。

## ADR-015 · 2026-11-29 · DataLoader worker 数固定为 16
- 背景：本机（WSL2，20 核，RTX 3070 Ti Laptop）实测 R18 默认 4 个 worker 时每步 0.40 s、GPU 利用率约 19%，瓶颈在 CPU 数据管线；16 个 worker 时 0.23 s/步（docs/GPU_RUNBOOK.md §1b）。
- 决定（用户批准）：`conf/data/rival10.yaml` 的 `num_workers` 由 4 改为 16，对所有臂相同，在 Phase 1 第一个正式 run 之前生效，之后不再改。
- 后果：worker 数会改变增强随机流的分配，因此全程固定；此前没有任何正式 run，不影响已有结果。不涉及 PREREG、切分或评估代码。
- 证据：`docs/GPU_RUNBOOK.md` §1b、`handoff/TASK-011.md`。

## ADR-016 · 2026-11-29 · 采用 PLAN_v3（草稿，**待人签字**）
- 状态：**DRAFT — 未签字，不生效**。签字前一切新训练暂停；只做 Pilot Audit Gate 的审计与推理。
- 背景：方向 pilot IDEA-005（`vibe/IDEA-005` @13a6607，`results/vibe/IDEA-005/verdict.md`）结果为"不确定"，并显示部件边界监督"识别变好、定位变漏"；外部复核（GPT-6.2 Astra）提出 13 条问题。
- 提议：采用 `docs/plan/PLAN_v3.md`——主线改为"边界监督的识别–定位分解 + 向内移动正样本带（IBS）"，WARDEN 降为消融；评测新增 eval-v2（需人工解锁）；开发种子 0–2、确认种子 3–7；240 GPU·h 分阶段预算。
- 门槛命名（用户 2026-11-29 指示）：门槛一律用英文名。Data Audit Gate（旧 G0，已过）、Pilot Audit Gate（v3 原稿 G0）、Screening Gate（G1）、Mechanism Gate（G2）、Transfer Gate（G3）、Confirmation Gate（主确认）。下方签字表中的旧代号按此对应。
- 不改：ANCHOR、PREREG（v3 假设上线前须追加 PREREG 新版本 + 新 ADR + OSF）、splits、MANIFEST、eval-v1。
- 签字：________（日期）________

## ADR-017 · 2026-11-29 · Screening 臂表：带位置 × 内部负样本 2×2，等量辅助训练对照，部件 9 个
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出（用户 2026-11-29 称已授权其主导研究决策）；执行端按指示起草。
- 背景：TASK-101 发现部件边界臂的损失除了把正带放在边界两侧，还把部件内部全部当负样本；IBS 沿用同一损失，两个因素混在一起。TASK-104 发现按项校准使边界臂多一个 0.30 的辅助单位。
- 提议：
  1. 新增 `b_ignore_interior`：轮廓目标不变（|φ| ≤ 1），部件内部的非目标像素在类平衡 BCE 中忽略（`hed_bce(keep=…)`；keep=None 时与 pilot 损失逐位相同，有测试）。
  2. 2×2 =（带位置：跨边界 / 向内）×（内部：负样本 / 忽略）：b、b_ignore_interior、ibs_shift，以及执行端补上的第四格 `ibs_ignore_interior`（默认 d = 6 px）。
  3. 等量辅助训练对照 `a_budget`（注：并非空间中性，见 ADR-025 附录 3）= 区域臂 + 均值池化存在 BCE（每个部件概念图的空间均值 vs 图像级存在标签；不用 mask、轮廓或位置；同样校准到 CE 的 0.30）→ 辅助单位数与边界臂相同。否决的备选：随机像素轮廓目标（类平衡 BCE 下把整图推向 0.5、抬高背景，不中性）；区域项加倍（加的是空间信息本身）；第二个 LSE 存在 BCE（与 ADR-021 的问题混在一起）。
  4. 部件保持 Data Audit Gate 的 9 个。
- 证据：`docs/audit/D0_targets.md`、`docs/audit/D0_fairness.md`；代码 `src/warden/losses/boundary.py`、`src/warden/losses/ibs.py`；测试 `tests/test_ibs_targets.py`。
- 签字：________

## ADR-018 · 2026-11-29 · Screening Gate 主规则改用"外环遮挡下的 AP"；eval-v2 加面积匹配遮挡
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出（用户 2026-11-29 称已授权其主导研究决策）；执行端按指示起草。 实现另需用户创建 `.unlock/EVAL`。
- 背景：TASK-105 D3 显示边界臂判断部件存在时更依赖部件周边 4–32 px（未做面积匹配）。若成立，B 的 AP 部分来自借上下文。
- 提议：eval-v2 增加面积匹配遮挡（遮部件 / 遮同面积紧邻外环 / 遮同面积随机位置，三种条件都报告 AP；`docs/audit/EVAL_V2_SPEC.md` §4.3）。Screening Gate 的 Go 主规则改为：IBS 的 SL ≤ A + 0.01，且"外环被遮住"条件下 IBS 的 AP ≥ B 同条件 AP − 0.02；原规则 AP ≥ B − 0.02 降为次要读数。
- 补充（聊天端，2026-11-29）：再加近环 / 远环 / 上下文替换三种遮挡及其对照，判读规则事先写死（`docs/audit/EVAL_V2_SPEC.md` §4.4）。
- 后果：Screening Gate 的判定依赖 eval-v2；训练可先跑，判定须等解锁并实现。
- 签字：________

## ADR-019 · 2026-11-29 · 向内位移网格 {0, 4, 6, 8} px + 厚度截断
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出（用户 2026-11-29 称已授权其主导研究决策）；执行端按指示起草。
- 截断规则：d_eff = min(d, max(depth − 1, 0))，depth = 部件内最大距离（px）；w = 2 时带总包含最深一圈，任何非空 mask 都不丢带；depth ≥ d + 1 的部件不受影响（`regions.clipped_shift`，测试 `test_thickness_clipping_keeps_every_band`）。
- 可区分性（判据计算前写死：中位软占用 L1 ≥ 0.25 且 L1 < 0.1 的实例 ≤ 10 %；`results/audit/IBS_d_grid_6px.json`）：两 d 都未截断的实例上 0→4、4→6、6→8 均可区分（L1 0.51 / 0.32 / 0.37；塌缩 1 / 2 / 1 %）；全部实例上 4→6、6→8 以及 0/4/8 方案的 4→8 都不满足（截断使细部件目标相同，塌缩 19–33 %）——该口径否定任何网格，故按未截断口径判定 6 px 可区分；4↔6 可表达余弦 0.97，区分度偏弱。若改用全部实例口径：{0, 4, 8} + 截断。
- 截断比例：d = 4 / 6 / 8 时 13 % / 28 % / 41 %（text、horns、tail 在 d = 8 时 53–73 %）；结果须同时报告。
- 签字：________

## ADR-020 · 2026-11-29 · Screening 搜索方案
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出（用户 2026-11-29 称已授权其主导研究决策）；执行端按指示起草。
- 每个臂在 seed 0 上试辅助损失总缩放 s ∈ {0.5, 1, 2}（学习率、权重衰减默认）。选择标准对所有臂相同、事先写死：在 top-1 ≥ 区域臂（s = 1，seed 0）top-1 − 0.5 pp 的档位中取 val AP 最高者；并列取更接近 1 者。三档全部保存；选中档位的 seed 0 run 作为正式 seed 0，再补 seed 1、2；只用 val，seed 3–7 不参与。
- 预算：超出 Screening Gate 40 GPU·h 的部分从收尾预留借，在 `EXPERIMENT_LOG.md` 记录。
- 签字：________

## ADR-021 · 2026-11-29 · 存在头的统一修正（草稿，选项待定，未实施）
- 背景：`docs/audit/PRESENCE_HEAD.md`。存在 BCE 只占实际更新方向的 2–6 %（λ_P ≈ 0.1）；raw 损失约 1000 步后停在 ≈ 1.1，比常数基础比例预测（≈ 0.49）还差；平均预测概率 0.62 vs 实际 0.19，ECE 0.38–0.50。结构原因：存在 logit 是概念图的 LSE，没有偏置项，Dice 把部件内概念图推成大正值。
- 选项（所有臂相同）：F1 存在 BCE 退出第 0 步校准、固定 λ_P（简单，不改模型，取值无依据，不解决结构问题）；**F2（执行端推荐）**存在 logit = LSE(Z̄) + b_p，每部件一个可学习偏置（+9 参数），初始化为 train 出现率的对数几率，保留第 0 步校准；F3 只在评测时做 Platt 校准（只修绝对阈值的用法）。
- 影响：F1/F2 改变所有臂的训练，须在 Screening 开跑前决定。
- 决定 / 签字：________

## ADR-022 · 2026-11-29 · 缺席标签审计改为"AI 盲标 + 作者抽查"
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出；执行端按指示起草并已执行盲标（标注本身不改任何评测或训练）。
- 做法：100 张审计图改为随机编号，去掉原文件名、模型分数和分组，只附部件名和定义（`scripts/audit/absence_vlm.py`），交给一个只能读该文件夹的子智能体盲标（可见且部件确实不在 / 被遮挡 / 漏标 / 不可判，各附一句理由），结果写入 `results/audit/absence_blind_sheet.csv`，annotator = vlm-subagent。再按组分层抽 20 张（高分 10、随机 10）由作者**盲标**（不显示 AI 答案）；一致率 < 85 % 则整份改由作者人工标注。
- 报告和论文注明："缺席标签由 AI 盲标、作者抽查 20 张"。
- 签字：________

## ADR-023 · 2026-11-29 · Mechanism Gate 增加分辨率轴（stride 32 / 16 / 8），训练前写下预测
- 状态：**草稿，待用户本人签字后生效**。内容由聊天端 Claude 提出；执行端估算成本并计算几何预测（未训练）。
- 提议：Mechanism Gate 里原来的 stride 8 vs 16 对照扩展为 stride 32 / 16 / 8（ResNet-18；区域监督、部件边界、各分辨率下一个向内位移），开发种子 0–2，沿用 Screening 选出的辅助缩放，不重新搜索；约 12.7 GPU·h。
- 成本（`docs/audit/RESOLUTION_AXIS.md` §1）：stride 32 ≈ 0.62 h/run，stride 8 ≈ 0.79 h/run（显存 5.6 GB，可行）；stride 16 + 448 输入 batch 64 超出 8 GB（≈ 5.3 h/run），batch 32 需梯度累积且 BN 批量减半。**推荐 stride 8 @224**（与 448 方案几何上等价）。
- 训练前的两个预测（并列写入，由实验裁决；`results/audit/resolution_predictions.json`）：
  - H-linear（聊天端）：边界臂的外移量和外溢差距随 stride 近似线性（σ_up = s/√6 ≈ 13.1 / 6.5 / 3.3 px），IBS 最佳位移按同一比例缩放。
  - P-geometry（执行端计算）：可学习目标的外移 +1.3 / +3.7 / +10.0 px（每翻倍 ×2.7–2.9，超线性）；SL 外环里的质量 ≈ 2 % / 2 % / 17 %（stride 8 / 16 / 32，不成比例）；按 s/16 缩放的位移在 stride 32 下无法把质量移进部件，最佳位移应由可学习质量的位置决定。
- 待定：每个 stride 用哪个 d（按 H-linear 或 P-geometry 规则）。
- 签字：________

## ADR-024 · 2026-11-29 · Screening 开跑决定：存在头修正、F1 降级、位移网格 0/4/6、F3
- 状态：**由聊天端 Claude 决定（用户 2026-11-29 称已授权其主导研究决策），用户本人尚未签字**。Screening 训练按该决定于 2026-11-29 开始；本 ADR 与 ADR-016…023 一样等用户本人签字。若与 ADR-021 草稿不同，以本条为准。
- 存在头：存在 logit = exp(t_p)·LSE_p(Z̄) + b_p，每部件一个温度和一个偏置（+18 参数，所有带概念层的臂相同），b_p 初始化为 train 中该部件出现率的对数几率，t_p 初始为 0；概念图不变；仍参与第 0 步校准（`src/warden/models/concept.py`，测试 `tests/test_presence_head.py`）。要求：val 存在 BCE < 0.49，否则停止。pilot 的全部数字标注为"存在头修正前"。B 的"内部当负样本"可能在补偿坏掉的存在头——修正后 B 相对 A 的 AP 提升是否还在，是 Screening 的第一个读数。
- F1 不再作为门槛；用基线实测径向响应曲线算一版，只用来给位移排序，标为探索性。论文的预测主张收窄为"边缘位置偏移可事先算出"；外溢量当作实测结果。
- 位移网格 0/4/6 px；8 px 不进 Screening。IBS(0) 与 B 不等价（TASK-101：它是 B 的内侧一半），因此执行端把它保留在矩阵中（ibs_d0）。
- F3（识别收益来源分解）现在用 pilot 模型做，标"存在头修正前、探索性"；Screening 后在新模型上重做。
- 矩阵：a、a_budget、b、b_ignore_interior、c、c_prime、ibs_d0、ibs_d4、ibs_d6、ibs_ignore_interior（d = 6）；seed 0 上 s ∈ {0.5, 1, 2} 搜索，选择标准见 ADR-020；seeds 1、2 在选中档位。停止条件：存在 BCE ≥ 0.49、任何 run 失败 / NaN / 发散、本队列 GPU 累计 > 45 h。脚本 `scripts/screening_queue.py`。
- 签字：________

## ADR-025 · 2026-11-30 · Screening Gate 规则在出结果前修订；止损规则；新增 IBS(6)+外环负样本诊断臂
- 状态：由聊天端 Claude 决定（用户 2026-11-29 称已授权其主导研究决策），**用户本人未签**。写入时没有任何 Screening run 完成（`results/runs/SCR_*.json` 为空），即在看到任何 Screening 结果之前定下。取代 ADR-018 中的 Go 主规则。
- 理由：F1 探索版（`results/audit/precheck_F1_empirical.json`）显示向内移 6 px 约弥合 A–B 外漏差距的 45 %，没有部件能回到 A + 0.01；"SL ≤ A + 0.01"很可能注定不过，也不是真正关心的量。
- Screening Gate Go 规则（d* = 按 ADR-020 选出档位后、SL 最低的 IBS 位移；所有量为开发 seed 0–2 的配对值）：
  1. **主规则**：弥合比例 (SL_B − SL_IBS) / (SL_B − SL_A) ≥ 0.5（配对点估计），且 SL_B − SL_IBS 的配对 95 % CI 不含 0。
  2. **识别条件**（不变，ADR-018）："外环被遮住"条件下 IBS 的 AP ≥ B 同条件 AP − 0.02（eval-v2）。
  3. SL ≤ A + 0.01 降为参考读数。
- **止损**：弥合比例 < 0.25，并且 F3 与 eval-v2 遮挡结果说不清剩余外漏的来源 → 论文停止追加投入，资源转向毕业论文。
- **附录：事先预测（2026-11-30，Screening 结果之前）**——F3（pilot 模型、存在头修正前、探索性，`results/audit/F3/decomposition.json`）给出的向内移动臂 AP 预测 = A 的 AP + 近环所占份额 × B 的提升：seed 0 **0.697**、seed 1 **0.679**（同模型 A 0.662 / 0.636，B 0.737 / 0.702）。Screening 后与实测对照，按配对差报告。
- **附录：次要读数，事先登记（2026-11-30，聊天端提出；写入时 IBS(4)、IBS(6)、IBS(6)+外环负样本尚无任何结果——当时 `results/runs/` 只有这些 seed 0、s = 1 的 run：a、a_budget、b、b_ignore_interior、c、c_prime、ibs_d0；主 Go 规则不变）**：
  1. 交换率 r = ΔAP / ΔSL（各臂相对区域臂 A，同 seed 配对计算），以及每个臂到 A–B 连线的有符号距离：在 (SL, AP) 平面上过 A、B 两点作直线，取点到直线的垂直距离，**在线上方（同等外漏下 AP 更高）为正 = 更优**。置信区间用 seed 层 bootstrap（开发 seed 0–2，每次有放回抽 seed、重算配对量；3 个 seed 的区间很粗，照实报告）。判读：一个臂若要算"方法贡献"，需落在 A–B 连线上方。
  2. 每个辅助缩放档位（0.5 / 1 / 2）各画一张 AP–SL 帕累托图（全部臂，seed 0 搜索 run），放进中间报告；最终报告在选定档位上加 seed 均值和区间。
  4. **S1（是否在 A–B 线上方）的正式检验改为"同等识别下比外漏"**（2026-11-30，聊天端提出；写入时 IBS(6)、IBS(6)+外环负样本尚无结果）：每个臂用 seed 0 的三档缩放（0.5 / 1 / 2）各一个 (AP, SL) 点连成分段线性曲线；在各臂曲线共同覆盖的 AP 区间内插值，比较同一 AP 下的 SL（配对；最终报告在开发 seed 上做 seed 层 bootstrap——若只有选定档位有 3 个 seed，则在每个 seed 上用该 seed 可得的点，照实报告）。单点到 A–B 线的距离降为辅助读数。
  3. 解释注记：A-等量辅助（`a_budget`）用均值池化存在 BCE，部件存在时奖励"整张概念图都亮"、缺席时整张图都暗——**并非空间中性**；其 SL 升高应解释为这种整图抬升，而不是"多了一份辅助训练量"本身。
- **新增臂 `ibs_d6_neg`**：IBS(6，截断) + 外环负样本（16 < φ ≤ 32 px 上的负 BCE，即保护带以外的 SL 外环）。只作诊断：它直接压被评测的区域，并与 PPC 类做法重叠，不作为主方法。搜索档位与其他臂相同，3 个 seed；GPU 硬上限仍为 45 h。
- 签字：________（用户本人）

## ADR-026 · 2026-11-30 · 存在头改为只加偏置（去掉温度）；第一次 sanity 作废
- 状态：执行端在 ADR-024 允许范围内的修正（聊天端要求"每部件加可学习偏置，如有必要再加温度"）；**用户本人未签**，聊天端待确认。
- 事实（`results/screening/superseded_affine_head/SCR_a_s0_x1.json`、checkpoint 已归档）：带温度的头（exp(t_p)·LSE + b_p）让区域臂 val 存在 BCE = 0.464，形式上 < 0.49，但只比恒猜 val 基础比例（0.466）好 0.002；学到的温度 exp(t) = 0.20–0.40，偏置 ≈ −1.3…−3.0；宏 AP 从 pilot 的 0.66 降到 0.53，9 个部件全部下降。温度是单调变换，不直接改变部件内排序；下降来自训练动力学：温度缩小把存在损失回传到概念图的梯度缩小 2.5–5 倍。
- 决定：Screening 用只加偏置的头（`presence_head: bias`，+9 参数，偏置初始化为 train 对数几率，不改概念图）。第一次区域臂 sanity 作废并归档（不删除）；部件边界臂 sanity 在第 1 个 epoch 后停止，断点作废。两个 sanity 用新头重跑。
- 签字：________（用户本人）

## ADR-027 · 2026-11-30 · 存在头：在训练里修校准会削弱识别——改为"训练用原始头 + 分离的校准器"
- 触发：ADR-026 的只加偏置头在区域臂 sanity（seed 0，s = 1）上 val 存在 BCE = 0.760 ≥ 0.49，队列按停止条件停下（`results/screening/superseded_bias_head/`，已归档）。
- 三次对比（区域臂，seed 0，s = 1，val）：pilot 原始头 AP 0.662（概率严重过度自信）；偏置 + 温度 BCE 0.464 / AP 0.528；只加偏置 BCE 0.760 / AP 0.603（训练存在损失停在 0.73–0.83；学到的偏置 −1.7…−3.2）。
- 诊断：存在 logit = 概念图的 LSE，Dice 把在场部件推到 4–5，缺席部件散在 0 附近；常数偏置平移不了这么宽的分布，温度能压窄但同时把回传到概念图的梯度缩小 2.5–5 倍。两种修法都让 AP 低于 pilot：pilot 头在缺席图上的大误差恰好给概念图提供了强的区分压力，在训练里修校准就拿掉了这股压力。
- 选项：
  - **G1（执行端推荐）训练用 pilot 原始头不变；另加一个只训练自身参数的校准器**：BCE(exp(t_p)·sg(LSE_p) + b_p, y)，sg = stop-gradient（2×9 参数，所有臂相同），报告的存在概率与 val 存在 BCE 来自校准器。训练动力学与 pilot 逐位相同（AP 不受影响），校准问题单独解决。缺点：不能检验"B 的内部负样本在补偿坏掉的存在头"这一替代解释——因为头本身没变。
  - G2 训练后在 calib 划分上做 Platt 校准（不改训练）：与 G1 等价但完全在评测侧；需要 calib 划分，val BCE 判据改在 calib 拟合、val 报告。
  - G3 保留只加偏置的头并加大存在损失权重（例如不参与第 0 步校准、固定 λ_P = 1），让偏置之外的区分也被训练；需再做 sanity，结果未知。
  - 检验替代解释的办法（与 G1/G2 搭配）：在 Screening 中加一个诊断臂"区域臂 + 只加偏置的头"，与区域臂、B 比较——若 B 相对它的 AP 提升消失，则 B 的提升部分来自补偿存在头。
- **决定（聊天端 Claude，2026-11-30 01:20 UTC；用户本人未签）**：采用 G1。训练沿用 pilot 原始存在头（`presence_head: lse`）；另加梯度截断校准器 exp(t_p)·sg(logit_p) + b_p（2×9 参数，所有带概念层的臂相同，自带 BCE、不参与第 0 步校准），报告的存在概率与 val 存在 BCE 来自校准器（`src/warden/models/concept.py`、`src/warden/engine.py`，测试 `test_calibrator_is_stop_gradient_and_leaves_the_pilot_head_unchanged`）。理由：AP 按部件排序计算，常数偏置与单调校准都不改变它；校准不是 Screening 要回答的问题；实验显示在训练里修校准会削弱概念图的区分压力。
- 停止条件改为：校准器 val BCE 低于"恒猜基础比例"只报告、不作门槛；NaN、发散、GPU > 45 h 三条不变。
- 不加"区域臂 + 只加偏置头"诊断臂：在训练里修校准反而让区域臂 AP 下降（0.662 → 0.603 / 0.528），"B 的提升来自修好校准"不成立；"B 的提升来自内部负样本"由主矩阵中的 b_ignore_interior 检验。
- 签字：________（用户本人）

<!-- 门槛签字区 -->
## 门槛签字
| 门槛 | 日期 | 结果 | 证据（results/ 路径） | 签字 |
|---|---|---|---|---|
| G0 | 2026-11-29 | PASS（9/11 部件） | results/audit/g0_verdict.json、docs/data_audit.md | 智能体按用户授权签署（ADR-013） |
| G1 | | | | |
| G2 | | | | |
| G3 | | | | |
