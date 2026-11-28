# WARDEN 完整实验计划 · 定稿 v3

> RIVAL10 部件边界监督 · 2026-11-28 · 锚点：`ANCHOR.md` v1
> 本文合并了三份材料：v1 实验计划（FATE）、v2 更新节、权威总报告。三者冲突时按以下优先级裁决：**v2 更新节 > 总报告 > v1**。每条裁决都记在附录 A，对应 `DECISIONS.md` 的 ADR-005。
> 方法名：WARDEN（Whitened Annulus Rejection Detector with Error-bounded Null），2026-11-28 由 SurroundNP 改名（ADR-006），代码包 `warden`。
> 本文是仓库里唯一的完整计划。`PLAN.md` 只记录当前阶段和下一步；`PREREG.md` 冻结后，以 PREREG 为准。

---

## 1. 执行摘要

**核心主张**：部件边界监督的价值不在于让模型"学会边缘"，而在于更换概念滤波器（匹配滤波器）的零假设：从"远背景"换成"部件紧邻、留有 guard band 的环带"。环带里有相邻部件和相似纹理，是最难区分的负样本。WARDEN（Whitened Annulus Rejection Detector with Error-bounded Null）把三件事统一到同一个检测偏转 d 上：部件定位、部件识别、部件缺席时的误报。它还能在训练前预测边界监督什么时候有用、什么时候有害。

**原创性定位**：在分割文献里，"把环带当难负样本"已有先例，包括 PPC loss（arXiv 2611.02305）、Wang et al. TIP 2024 和 Contextrast（CVPR 2024）。所以 WARDEN 的原创内核放在下面四点，而不是"环带负样本"本身：

1. 以带 guard band 的环带作为概念滤波器 NP 检验的零分布，训练目标是 Fisher 偏转加训练期 CFAR 阈值。
2. 一条分布无关的 cos²θ 恒等式，加上 Cantelli 界 `max(P_FA, P_miss) ≤ 1/(1+D/2)`。它能在训练前预测 region-only 监督会损失多少判别力。
3. 分辨率混叠导致收益按 (1−η)² 衰减（η ≈ κ/s）。
4. 同类缺席误报的有限样本 split/Mondrian conformal 保证。

**三个判决实验**（不是"加模块涨点"）：
- C5（annulus-only）和 D3（PPC-port）判定"边界的价值 = 环带难负样本"是否成立。
- conformal 实测误报率 ≤ α。
- 预注册的 θ_p / s_p / q_p 预测律能否预测每个部件的增益 Δ_p。

**投稿**：2027-02-28 过 G3 后二选一，ICCV 2027 或 NeurIPS 2027（两者审稿期重叠，不能一稿两投）。NeurIPS 按最早的预测截稿（摘要 05-03、全文 05-05）规划。被拒后转 AAAI 2028 / ICLR 2028 / TIP / TMM。B 类保底是 ICASSP 2028 短文（内容不与长文重叠）或 Pattern Recognition。

---

## 2. 锚点与硬约束

导师原题与硬约束以 `ANCHOR.md` 为准。下面的 7 条是从计划文本中重建的硬约束，**需要你与 claude.ai Project 中的 ANCHOR.md v1 逐字核对**；不一致时以 Project 版本覆盖仓库版本。

| # | 硬约束 | 对应假设 |
|---|---|---|
| A1 | 主数据集 RIVAL10；模型是带部件概念滤波器的 CNN（ResNet） | 全部 |
| A2 | 三臂必跑且忠实于原题：A region-only / B +part boundary / C +generic image edge | H1, H2 |
| A3 | 同时评估部件**定位**和部件**识别** | H1, H3 |
| A4 | 评估部件**缺席**时的误报 | H5 |
| A5 | 分析边界监督与 region 监督的**交互** | H4 |
| A6 | 分析部件尺寸与边界质量的影响 | H6 |
| A7 | 报告分类代价与抑制诊断（模型是否真的依赖该部件） | H7 |

任何任务卡都必须挂到上表的某一条，挂不上的进 `ideas/parking_lot.md`。

---

## 3. 研究问题与可证伪假设（H1–H7，定稿编号）

v1 与总报告的假设编号互相冲突。定稿统一为 7 条，顺序是导师原题在前、本文原创在后。旧编号的映射见附录 A。

| 假设 | 内容 | 检验 | 证伪 / 判读条件 | ANCHOR |
|---|---|---|---|---|
| **H1** 原题 | 部件边界监督 B 是否优于 region-only A。**预注册预测**（§5.8）：B 的 Boundary F 优于 A，但在三个主指标上与 A 等价 | B vs A；三个主指标用 TOST（等价界 δ 在 PREREG 写死），BF 用配对检验 | 若 B 在 ≥2 个主指标上显著优于 A，预测被证伪（照实报告） | A2, A3 |
| **H2** | 部件特定边界 B 不劣于通用边缘 C | B vs C，正像素预算对齐 | C 显著优于 B 时证伪；C ≈ B 时结论为"部件特异性无用" | A2 |
| **H3** | WARDEN 优于 A | WARDEN vs A，三个主指标，Holm 校正 | 少于 2 个主指标 CI 不跨 0，或方向不一致 | A3 |
| **H4** 机制判决 | 边界的价值来自环带难负样本；WARDEN 的 Fisher/CFAR 目标另有独立增益 | C5、D3 与 WARDEN、B、A 比较；C5 解释的 SL 增益比例 | C5 ≤ A 则"环带价值"被证伪；C5 解释 ≥70% 时，说明形式化的价值主要在解释和预测；WARDEN > C5 且 WARDEN > D3 时，Fisher/CFAR 有独立贡献 | A5 |
| **H5** | WARDEN 降低同类缺席误报；conformal 阈值下实测误报率 ≤ α | FPR@95；α ∈ {0.01, 0.05, 0.1} 的校准误差 | FPR 不低于 A，或实测 FPR > α + 2·SE（二项） | A4 |
| **H6** 预测律 | Δ_p 随 1−cos²θ_p、log s_p、q_p 增大；s_p < 2 的部件收益接近 0 甚至为负 | 留一部件 Spearman ρ，置换检验 10⁴ 次 | ρ 的 95% CI 下界 ≤ 0 | A6 |
| **H7** | 分类精度非劣；分类对部件滤波器的依赖更强、更有选择性 | 非劣效检验 + 抑制诊断 | top-1 差的 95% CI 下界 ≤ −0.5pp；或 DR、选择性不高于 A | A7 |

任何假设被证伪，都作为负结果写进论文，不删除。

---

## 4. 原创性与最近邻工作

完整的查新记录在 `docs/lit/NOVELTY_LOG.md`。必须正面引用的最近邻：

| 工作 | 重合 | 区别 / 处理 |
|---|---|---|
| **PPC loss**（arXiv 2611.02305，NEC 2026） | 用物体外侧环带做难负样本 | 分割解码器上的 InfoNCE；无 Fisher/NP、guard band、理论预测和缺席保证。作为 **D3 对照**正面比较 |
| Wang et al. TIP 2024 boundary-aware prototype；Contextrast（CVPR 2024）/ Contextrast++ | 边界邻近像素是更难的负样本 | 都在分割任务里，不涉及概念滤波器 |
| ICNN（CVPR 2018） | 一个滤波器对应一个部件；负模板处理缺席 | 无监督、无环带、无误报控制 |
| Aniraj 等 2026（arXiv 2605.06095）、IsoPartFormer（2611.22853）、DisParQ（2610.09802） | 部件内泄漏 | 只在 ViT 上；用结构隔离缓解。WARDEN 是单阶段训练目标 |
| SL-CBM（AAAI 2026，代码 Uzukidd/sl-cbm） | RIVAL10 概念定位，C-IoU | 唯一同数据集竞品：必比，并对齐 C-IoU |
| Rao Energy（ICCV 2023）、ALIGN（AAAI 2026）、CAMAL（2605.08325）、AIM（ICCV 2025）、RRR | mask 引导训练 | 负样本都是"mask 外的全部区域"，即理论里的 region-only 情形 |
| Conformal limited-FP（ICML 2022）、conformal CBM、NP 分类、DL-CFAR | 带误报保证的阈值 | 工具已有；新意在于零分布定义（同类缺席 + 环带）与 Mondrian 分组 |

写法：引言用"部件内泄漏"开场。"边界加权"和"conformal 阈值"都不单独写成贡献；贡献是匹配滤波视角下的统一、C5/D3 判决和可预测定律。

---

## 5. 方法：WARDEN

WARDEN 只修改损失和测试期阈值，不增加参数。所有臂共用同一个模型骨架，容量完全相同。

### 5.1 自建概念滤波器模型（所有臂共用）

- **骨干**：ResNet-50 为主，ResNet-18 用于快速迭代，都用 ImageNet 预训练（timm，权重名与哈希写进 config）。layer4 用 dilation，输出 stride 16（224 输入时特征图 14×14）。**所有部件都挂在这一层**。"stride 32 / 按 s_p 分层挂载"改为消融项。
- **从头训练的 R18**：只用来检查各臂排序是否稳定（应对 ImageNet 泄漏），稳定的标准是 Kendall τ ≥ 0.8。
- **概念层**：3×3 conv，C_in → 512 通道，后接 BN 和 ReLU。纳入的 P 个部件各配 m = 4 个滤波器，其余 K_f = 512 − 4P 个是自由滤波器。所有臂的总通道数都固定为 512。P 由 Phase 0 审计决定（6–11）。
- **存在 logit**：先对 m 个响应图逐像素取 max，得到 Z̄_p；再做 LSE 池化 `ℓ_p = (1/r) log Σ_u exp(r·Z̄_p(u))`，r = 5。
- **分类头**：512 通道 GAP 后接 linear(10)。另设 CBM 变体（只把 4P 个概念通道送进分类器），用于依赖诊断。
- **初始化消融**：random / MF（部件内特征均值模板）/ Fisher（S⁻¹Δ，用冻结特征估计）。
- **训练配方**：SGD，momentum 0.9；backbone lr 1e-3，head lr 1e-2；cosine 调度，30 epoch，batch 64，wd 1e-4，AMP。增强为 RandomResizedCrop(0.6–1) 和水平翻转，与 mask 同步。
- 导师组内部的 concept-filter 代码拿到后，两个版本都跑 Arm A 并报告一致性；主结论以导师版为准。

### 5.2 区域定义（带 guard band）

对每个部件 mask，在原分辨率上计算有符号距离 φ_p（内部为负），再按面积平均下采样到特征分辨率，离线缓存。设 g 为 guard 宽度、r 为参考带宽度，单位都是特征格。

```
I = M_p                                   部件内部
B = {−r < φ_p ≤ 0}                        内侧边界带（flux 项用）
O_{g,r} = dil(M_p, g+r) \ dil(M_p, g)     环带零分布（guard band 不计入）
F = 其余                                  远背景
```

默认 g = 1、r = 1（stride 16 下对应 16 px）。消融网格 g ∈ {0, 1, 2}、r ∈ {1, 2}。部件由多个连通块组成时，环带按并集计算；超出图像的部分不计。

### 5.3 损失

**Arm A（region-only，导师要求的 baseline）**

```
L_A = L_CE + λ_R Σ_{p: a_p=1} (1 − Dice(σ(Z̄_p), M̃_p)) + λ_P Σ_p BCE(ℓ_p, a_p)
```

**WARDEN** 在 A 的基础上加两项必选项和一项可选项：

```
L_SNP = L_A + λ_S L_SNR + λ_C L_CFAR [+ λ_G L_flux]

D_p    = [(m_I − m_O)_+]² / (v_I + v_O + ε)          # 用 q_p 加权，EMA 跨 batch 平滑
L_SNR  = −Σ_p log(1 + D_p)

L_CFAR = E_{a_p=0} softplus((max_u Z̄_p − τ_p)/T) + E_{a_p=1} softplus((τ_p − max_{u∈I} Z̄_p)/T)
         # τ_p = 零分布（环带像素响应 ∪ 同类缺席图的全图最大响应）的 EMA (1−α) 分位，stop-grad
         # 每个部件每步需要 ≥ 1/α 个零样本，不足时用跨 batch memory queue 补

L_flux = −Σ_p q_p Σ_{u∈B∪O} ⟨∇Ā_p, −∇φ_p⟩ / (‖∇Ā_p‖ + ε)   # 可选；若 D2 ≈ flux，就删掉
```

**边界质量 q_p** 只用 mask 自身的统计量：polygon 顶点密度、±1 px 形态学扰动下的 IoU 稳定性、周长/面积比。它不看图像，也不看模型。

### 5.4 测试期：split / Mondrian conformal 阈值

在 calibration 子集上，取部件 p 缺席的 n_p 张图，计算分数 `S_i = max_u Z̄_p`，阈值取 `τ̂_p = S_(k)`，其中 `k = ⌈(n_p+1)(1−α)⌉`。

- 在可交换性下，`P(S_test > τ̂_p | a_p = 0) ≤ α`；无并列时还有下界 `≥ α − 1/(n_p+1)`。
- 需要 `n_p ≥ 1/α − 1`：α = 0.05 时 19 张，α = 0.1 时 9 张，α = 0.01 时 99 张。
- Mondrian 版按 (部件, 类别) 分组，每组单独满足样本量要求。不足的组合并到部件级，并单独标注。平凡的组（例如 car 类几乎从不出现 wings）不算作证据。
- 额外报告 calibration-conditional 的 (α, δ) 版本：给定校准集后，真实 FPR 服从 Beta(n+1−l, l)；选 l，使该分布的 1−δ 分位 ≤ α。

### 5.5 理论（论文中写作"命题 + 预测"，由实验检验）

| 命题 | 内容 | 检验 / 失效条件 |
|---|---|---|
| **P1** Fisher / WMF | D(w) = (wᵀΔ)²/(wᵀSw) ≤ ΔᵀS⁻¹Δ，等号当且仅当 w* ∝ S⁻¹Δ。等协方差高斯下这就是 whitened matched filter，且 P_D = Q(Q⁻¹(α) − d) | 冻结特征上线性探针与 MLP 探针的 I-vs-O AUC 差距 > 0.05 时，线性近似不足 |
| **P1′** 主定理（分布无关） | 由 Cantelli 不等式，`max(P_FA, P_miss) ≤ 1/(1+D/2)` | 不需要分布假设；高斯 NP 是它的紧特例 |
| **P2** cos²θ 恒等式 | region-only 的最优滤波器 w_R 满足 `D_IO(w_R) = D*·cos²θ_S`（精确恒等式）；θ_p 可在训练前用冻结特征估计 | 同时报告训练前和训练后的 θ_p；预注册 Spearman(1−cos²θ_p, Δ_p) |
| **P3** 混叠 | η ≈ κ/s，偏转按 (1−η_I−η_O)² 衰减；s ≲ κ（约 3.5）时边界/环带项等于注入噪声；guard band 使 η_O 指数下降 | Δ_p 随 log s_p 单调上升；s_p < 2 的部件（beak、colored-eyes 最可能）Δ_p ≈ 0 或 < 0 |
| §5.6 CFAR ≈ NP | 固定 τ_p 后，P_FA ≈ α 自动满足；stop-grad 防止阈值与响应合谋退化 | batch 内零样本不足时分位估计方差大，用 memory queue |
| §5.7 flux 与 SDF | 分部积分可得：flux = 带边界响应差 − 曲率加权的区域项；它与 Kervadec 损失只差曲率加权 | D2 是 flux 的正确对照；D2 ≈ flux 时删掉 flux |
| §5.8 HED ≠ 判别 | 边界 BCE 让响应落在轮廓上，I 侧与 O 侧各得约一半，所以 m_I − m_O ≈ 0 | 即 H1 的预注册预测 |
| §5.9 q_p 偏差-方差 | 最优权重 ∝ 1/Var_p，q_p 是 Var_p 的代理 | C4 剂量曲线：收益随 δ 单调下降，且 q 加权让曲线变平；否则删掉 q |

完整推导见总报告第四节，论文附录照搬并补全证明。

---

## 6. 臂、对照与基线

### 6.1 内部臂与对照

所有臂共用同一个模型、同一批图像、同一切分、同一训练预算和搜索预算，只有 `arm` 字段不同。

| ID | 名称 | 改变什么 | 用途 |
|---|---|---|---|
| P0 | plain ResNet | 无概念层，用 Grad-CAM 读出定位 | "打败普通 ResNet"的参照 |
| A | region-only | 概念层 + Dice + 存在 BCE | 导师要求的 baseline |
| B | + part boundary | A + HED class-balanced BCE；目标为部件轮廓带（上采样后 2 px 宽） | 原题的字面实现；正像素数记为 N_B |
| C | + generic edge | 损失与 B 相同；目标为 PiDiNet 边缘（NMS + 阈值），取物体 bbox 内 top-k，正像素数 = N_B（误差 ≤1%） | image-edge 对照 |
| **WARDEN** | WARDEN | A + SNR + CFAR（+flux）+ q 加权 + guard band；测试期用 conformal 阈值 | 本文方法 |
| C2 | shuffled-part contour | 同类其他图像的同一部件轮廓，按 bbox 对齐 | 排除"任意部件形状先验" |
| C3 | wrong-part contour | 同一图像中另一个部件的轮廓 | 排除"图内任意边界" |
| C4 | perturbed contour | 形态学/弹性扰动，Hausdorff δ ∈ {1, 2, 4, 8} px | 边界质量的剂量曲线 |
| C5 | annulus-only | A + 把环带像素作为 Dice/BCE 的负样本加权（无 Fisher/CFAR） | **机制判决（H4）** |
| D2 | SDF-only | A + Kervadec boundary loss（作用在概念响应图上） | 证明不是"移植分割损失" |
| D3 | PPC-port | A + PPC 各向同性环带原型对比（2611.02305，按论文重实现） | **最近邻正面对比** |

### 6.2 外部基线（同骨干、同切分、同搜索预算；只用于对齐文献水平，不支撑因果结论）

SL-CBM（必比，原生 RIVAL10）、Rao Energy、RRR、CBM（Koh 2020）、ICNN、ProtoPNet / PIP-Net、LCBM；冲 A 时再加 ALIGN、CAMAL、AIM。没有官方代码的方法，论文中注明"重实现"。

### 6.3 公平性规则（`fairness-check` skill + CI 强制）

- 所有臂继承同一份 `conf/config.yaml`；配置 diff 只允许出现在 `arm` 字段。
- 参数量、epoch、增强、优化器、batch、学习率调度完全一致。
- 每臂（含外部基线）做 16 次 Optuna TPE 试验，只在 val 上选择。选择指标是预注册的复合指标 AP − SL，约束为 top-1 ≥ A − 0.5pp。
- **辅助梯度匹配**：每个辅助项的 λ 先按"第 0 步辅助梯度范数 = CE 梯度范数的 30%"定标，搜索只调一个共享的缩放系数。
- B 与 C 的目标正像素数差异 ≤ 1%。
- 阈值和超参数不碰 test 集。
- seed 列表固定；切分 hash 写入每个 run 的 config。

---

## 7. 指标

### 7.1 主指标（三个，冻结在 PREREG）

记 Ā_p 为部件 p 的 m 个滤波器响应取 max、ReLU、bilinear 上采样到 224 后的响应图，M 为部件 mask，O 为像素级环带（g、r 按 stride 换算：g = r = 16 px）。

| 指标 | 定义 | 方向 |
|---|---|---|
| **Surround Leakage (SL)** | `Σ_O Ā / Σ_{M∪O} Ā`，只在部件存在的图上计算；附 g = 0 的版本 | ↓ |
| **部件识别 AP** | 存在 logit ℓ_p 的 per-part AP，取宏平均；另报 AUROC 和 balanced accuracy | ↑ |
| **同类缺席 FPR@95** | 在 val 上取存在样本 TPR = 95% 的阈值；测试集上同类且部件缺席图像的误报率 | ↓ |

### 7.2 辅助指标（全部进附录，不挑着报）

| 指标 | 定义 | 对应 |
|---|---|---|
| Energy-in-Mask / EPG | Σ_M Ā / Σ Ā，按部件面积分层报告 | H1/H3 |
| IoU@q | Ā 取 top-q% 二值化（q = GT 面积比）后与 M 的 IoU | H1/H3 |
| ND-IoU | Network Dissection 式：全数据集 top-0.5% 分位阈值 | 对齐 Bau 2017 |
| C-IoU | **以 SL-CBM 官方实现为准**，自实现必须与之交叉核对 | 对齐 SL-CBM |
| Pointing game | argmax Ā 落在 M 的 15 px 容差内 | H1/H3 |
| Boundary F-score | 二值图轮廓与 GT 轮廓在 2 px 容差内的 F1 | H1/H2 |
| Part Specificity | 采用 Aniraj 2026 的定义（Phase 0 核实原文后写进 protocol） | H4 |
| Conformal 校准误差 | 实测 FPR − α，附二项 95% CI | H5 |
| ARR | 缺席图 max Ā 均值 / 存在图 max Ā 均值 | H5 |
| top-1 / RIVAL10 前景-背景噪声敏感度 | 标准协议 | H7 |
| 抑制依赖 DR | Δ_S/Δ_C：对选定滤波器集合与激活匹配（均值 ±5%，稀疏度、梯度×激活取最近邻）的对照集合分别做 mean-ablation，比较含该部件图像上的精度下降 | H7 |
| 抑制选择性 | Δ_S(含部件图) − Δ_S(不含部件图) | H7 |
| 部件噪声敏感度 | 在 M 内与 O 内加高斯噪声时的精度下降之比 | H7 |

### 7.3 评测协议（`conf/eval/protocol_v1.yaml`，随 eval-v1.0 一起冻结）

上采样统一用 bilinear。SL 默认 g = r = 16 px。BF 容差 2 px，pointing 容差 15 px。FPR@95 的阈值只在 val 上确定，conformal 只用 calib。α ∈ {0.01, 0.05, 0.1}。部件列表由 Phase 0 审计确定。7 个整物体属性（metallic、hairy、wet、tall、long、rectangular、patterned）不进部件指标。所有指标先在合成玩具图上通过金标准测试（误差 ≤ 1e-6），再用于真实结果。

---

## 8. 统计与预注册

- **Seeds**：固定为 [0..9]。试错阶段 3 个；主表的关键比较（A / B / C / WARDEN / C5 / D3 × R50）用 10 个；其余 5 个。
- **配对比较**：同一张图在两个臂上的指标差做 Wilcoxon 符号秩检验；seed 级（n = 10）也做一次。CI 用"先抽 seed、再抽图像"的层次 bootstrap，10⁴ 次。
- **多重比较**：每个假设内部用 Holm 校正。效应量：图像级报 Cliff's δ，seed 级报配对 Cohen's d。
- **等价 / 非劣**：H1 用 TOST，等价界写进 PREREG；H7 要求 top-1 差的 95% CI 下界 > −0.5pp。
- **预测模型（H6）**：`Δ_p = β0 + β1(1−cos²θ_p) + β2 log s_p + β3 q_p`，预注册 β1、β2、β3 > 0。分析单元取 (部件, 类别) 组合，预计 25–35 个。用留一部件交叉验证，报 Spearman ρ、bootstrap CI 和置换检验（10⁴ 次）。
- **样本量标注**：每个结果表注明 n_p；同类缺席样本 < 30 的部件单列，不进平均。
- **PREREG.md** 在 Phase 1 开跑前定稿，打 tag `prereg-v1` 并上传 OSF 取时间戳。内容包括：纳入的部件列表、主指标、H1–H7 的证伪条件、检验方法、等价界、seed、搜索预算、事前 θ_p / s_p / q_p 表与增益预测、排除与停止规则、分析代码的 commit hash。之后只能追加；事后分析一律标注 exploratory。

---

## 9. 阶段、门槛与时间表

Phase 1–3 用 R18 × 3 seeds 快速试错，Phase 4 才跑完整矩阵。每道门槛都要你在 `DECISIONS.md` 签字，之后才能进入下一阶段。

| 阶段 | 日期 | 内容 | 门槛 |
|---|---|---|---|
| **Phase 0** 审计与冻结 | 12-01 → 12-20 | 仓库与强制层；RIVAL10 下载和 MANIFEST；切分（train/val/calib = 16,878/2,110/2,110，按类分层；test 5,286 不动）；审计 11 个局部部件的面积、s_p（stride 16）、q_p、(部件, 类别) 缺席计数、多连通比例，每部件人工目检 50 张；SDF / 环带 / 轮廓 / PiDiNet 缓存；金标准测试；在冻结 R50 特征上做事前 θ_p、D*_p 和线性/MLP 探针；PREREG 定稿；索取导师内部代码 | **G0（12-20）**：至少 6 个部件同时满足 calib 中缺席图 ≥ 19 张且 stride 16 下中位 s_p ≥ 1（目标 8 个）。不满足时，α 放宽到 0.1 或合并类别，并把 PartImageNet 升为主数据之一 |
| **Phase 1** baseline | 12-21 → 01-17 | P0、A、B、C 的 Optuna 搜索和 R18 × 3；验证 B/C 正像素匹配和梯度范数匹配；训练后 θ_p | **G1（01-17）**：A 的 top-1 与 P0 相差 ≤ 1pp；A 的 SL 低于 P0 的 Grad-CAM；fairness-check 全部 PASS |
| **Phase 2** 机制与方法 | 01-18 → 02-14 | WARDEN v1、C5、D2、D3、C2–C4（R18 × 3）；消融：逐项去掉 SNR/CFAR/flux/q，扫 g、r，三种初始化，m，PCGrad 开关（记录梯度余弦） | **G2（02-14）**：读 H1–H4 的方向。若 B ≈ A 且 C5 ≈ A（主指标差的 CI 都跨 0），转为"边界何时无用"的实证路线 |
| **Phase 3** 跨数据集预实验 | 02-15 → 02-28 | PartImageNet 上的 A/B/C/WARDEN/C5（R18 × 3），排除与 RIVAL10 重叠的图像；DINOv2 预实验 | **G3（02-28）**：WARDEN 对 A 在至少 2 个主指标上 CI 不跨 0，top-1 非劣，且 PartImageNet 上方向一致 → 评估是否冲 ICCV 2027（预测截稿约 03-01 / 03-05，写作必须在 2 月并行）；否则转 NeurIPS 2027 |
| **Phase 4** 完整矩阵 | 03-01 → 03-31 | 主臂 × R50 × 10 seeds，R18 × 5；C2–C4、D2、D3 各 5 seeds；conformal 评估（α 三档，含 Mondrian 和 calibration-conditional）；抑制诊断；部件遮挡（灰块/纹理，对照为等面积随机遮挡） | — |
| **Phase 5** 泛化与预测 | 04-01 → 04-20 | PartImageNet++、Pascal-Part；外部基线；DINOv2 ViT-B/14 迁移；SAM 3 伪 mask；H6 留一部件检验 | — |
| **Phase 6** 写作与投稿 | 04-21 → 05-03 | 图表只从 `make_tables.py` 生成；red-team 按 §18 逐条攻击；NeurIPS 摘要 05-03、全文 05-05（按最早预测） | — |

---

## 10. 算力

单次耗时是估计值，Phase 1 实测后替换：A100 上 R18 约 5–10 min/run，R50 约 10–15 min/run；较弱的卡按 v1 的估计 R18 约 1 h、R50 约 2.5 h 计。

| 阶段 | 训练次数（不含搜索） | 搜索 | 内容 |
|---|---|---|---|
| Phase 1 | 14 | 4 臂 × 16 | P0/A/B/C × 3 seeds + 从头训练的 R18 2 次 |
| Phase 2 | 约 60 | WARDEN、C5、D2、D3 各 16 | 7 个臂 × 3 seeds + 约 13 个消融配置 × 3 seeds |
| Phase 3 | 18 | 0 | PartImageNet 5 臂 × 3 + DINOv2 预实验 |
| Phase 4 | 约 120 | 0 | 6 个关键臂 × R50 × 10 + 主臂 × R18 × 5 + 对照 × 5 |
| Phase 5 | 约 40 | 外部基线各 16 | 跨数据集 + 外部基线 + ViT + SAM |

合计约 250–300 GPU·h（A100 口径），与总报告的估计一致。

---

## 11. 投稿路线（日期均为第三方预测或往年推算，非官方公告）

| Venue | CCF 第七版 | 截稿 |
|---|---|---|
| ICCV 2027（香港，10-03 至 10-07） | A | 预测摘要 03-01，全文 03-05 至 03-08 |
| NeurIPS 2027 | A | 预测摘要 05-03 至 05-14，全文 05-05 至 05-21，**按最早日期规划** |
| AAAI 2028 / ICLR 2028 | A | 往年为 8 月 / 9–10 月 |
| TIP / TMM | A 类期刊 | 滚动投稿 |
| ICASSP 2028 | B | 往年为 9 月；短文只讲 conformal 校准与匹配滤波解释，不与长文重叠 |
| Pattern Recognition | 第六版为 B，第七版待查 | 滚动投稿 |
| IJCAI 2027（摘要 01-05）、ICME 2027（全文 12-30）、ECCV（偶数年） | B | 本计划不依赖 |

---

## 12. 冻结协议（开跑前）

原则：**方法可以随便改，尺子不能改。** 数据、切分、指标代码、评测参数、seed 和搜索预算在 Phase 1 开跑前冻结。之后任何改动都要升版本、写 ADR，并重跑受影响的全部数字。冻结靠三层保证：哈希清单发现被改，hook 阻止被改，CI 金标准测试发现算错。

| 冻结对象 | 位置 | 冻结方式 | 校验 |
|---|---|---|---|
| RIVAL10 原始数据 | 服务器 `data/raw/rival10/`（不进 git） | 只读权限；`data/MANIFEST_rival10_v1.sha256` | `scripts/verify_data.py` 在每次训练启动时运行，不一致就退出 |
| 切分 | `splits/rival10_v1.json` | sha256 写进 PREREG；hook 拦截编辑 | 每个 run 的 config 记录 split_hash |
| 派生缓存 | `cache/<类型>/<mask_hash>_<代码版本>/` | 只由 `scripts/build_cache.py` 生成，新版本写新目录 | `cache/MANIFEST.json` + 抽样重算 |
| 指标与评测代码 | `src/warden/eval/` | git tag `eval-v1.0`；`src/warden/eval/EVAL_MANIFEST.json` | `tests/golden/`，误差 ≤ 1e-6 |
| 评测协议参数 | `conf/eval/protocol_v1.yaml` | 随 eval-v1.0 一起打 tag | 同上 |
| PREREG | `PREREG.md` | tag `prereg-v1` + OSF 时间戳 | 论文引用 tag 对应的 commit hash |
| seed 与搜索预算 | `conf/seeds.yaml`、`conf/search.yaml` | 写进 PREREG | fairness-check |
| 权重与环境 | `conf/model/*.yaml`、`uv.lock` | 权重名 + 哈希；torch/CUDA 版本锁定 | 每个 run 把 pip freeze 上传 W&B |

**冻结的触发时机（定稿新增，见 ADR-004）**：hook 对 `PREREG.md` 和 `splits/` 的拦截，在 tag `prereg-v1` 存在后生效；对 `src/warden/eval/` 和 `conf/eval/` 的拦截，在 tag `eval-v1.0` 存在后生效。这样 Phase 0 才能编写这些文件。`ANCHOR.md`、`data/MANIFEST*` 和 `logs/TEST_ACCESS.log` 始终拦截。

**测试集访问**：测试集只能通过 `scripts/final_eval.py --confirm-test` 读取，其他代码读到 test id 就报错。每次访问都自动追加到 `logs/TEST_ACCESS.log`（时间、commit、run id、调用人）。主表每个臂只跑一次，访问次数写进论文附录。智能体无权调用 final_eval.py（`permissions.deny`），只有你手动跑。

**数字生产线只有一条**：W&B 或 `results/*.csv` → `scripts/make_tables.py` → `paper/tables/*.tex`，论文用 `\input` 引入，不允许手抄数字。结果表里每一行都带 eval 版本号。

**改尺子的流程**：你创建 `.unlock/EVAL` → metric-auditor 修改代码并更新金标准测试 → 升版本到 eval-v1.1 → 写 ADR → 删掉 `.unlock/EVAL` → 重跑所有用到旧版本的数字。

---

## 13. 仓库架构

仓库是唯一的真相来源。"建议"写进 CLAUDE.md 和 rules；"必须"由 hook、权限和 CI 强制执行。

```
final_project/                    (= warden)
├── ANCHOR.md CLAUDE.md PLAN.md PREREG.md DECISIONS.md EXPERIMENT_LOG.md
├── conf/        Hydra: config.yaml data/ model/ arm/ loss/ experiment/ eval/protocol_v1.yaml seeds.yaml search.yaml
├── splits/      rival10_v1.json（冻结）
├── data/        MANIFEST_*.sha256（进 git）；raw/ 不进 git
├── src/warden/     data/ models/ losses/ conformal/ theory/ eval/（冻结，含 EVAL_MANIFEST.json）
├── scripts/     verify_data make_splits build_cache audit_masks train final_eval make_tables manifest fairness_check prereg_guard
├── tests/       golden/（合成玩具图 + 金标准值）+ 单元测试
├── ideas/       INBOX.md cards/ parking_lot.md
├── handoff/     TASK-xxx.md
├── docs/        EXPERIMENT_PLAN.md（本文）data_audit.md lit/{NOVELTY_LOG.md, notes/}
├── logs/        TEST_ACCESS.log（只追加）
├── results/     只放汇总 csv/json
├── paper/       main.tex tables/ refs.bib
└── .claude/     settings.json hooks/ rules/ agents/ skills/ agent-memory/
```

| 位置 | 放什么 | 不放什么 |
|---|---|---|
| GitHub 私有仓库 | 代码、conf、tests、splits、MANIFEST、核心文档、`.claude/`、docs、paper | 原始数据、缓存、checkpoint、密钥、个人配置 |
| GPU 服务器 / 本机（gitignore） | `data/raw/`、`cache/`、`checkpoints/`、`wandb/`、`CLAUDE.local.md`、`.claude/settings.local.json`、`.unlock/` | 任何"只在这里才有"的关键信息 |
| W&B | run 指标、config、pip freeze、模型 artifact | 协议与决策 |
| claude.ai Project | ANCHOR 副本、计划索引、每周周报 | 代码与数字 |
| OSF | PREREG 时间戳 | — |

**强制层**：
- PreToolUse hook `protect-paths.sh` 拦截对受保护路径的 Edit/Write。另有一个 Skill matcher，在本仓库拦截 `fate-research:*` skill，防止两个项目串源。
- SessionStart hook `session-context.sh` 在启动和压缩后重新注入三样东西：ANCHOR 硬约束、PLAN 当前阶段与门槛、`git log --oneline -5`。
- `permissions.deny` 禁止运行 final_eval.py。
- hook 拦不住 Bash 里的 sed 或重定向，所以受保护文件同时 `chmod a-w`（`scripts/freeze.sh`），并由 CI 校验哈希。
- CI 对每个 PR 做四项检查：金标准测试、fairness-check、MANIFEST 哈希、prereg-guard（修改受保护文件的 PR 必须同时修改 DECISIONS.md 并引用 ADR 编号）。main 分支开启保护。

**分支**：`main` 受保护；每个臂一个 `exp/<臂名>` 分支加 worktree；快速试错用 `vibe/<IDEA-id>`，不直接合并；`paper` 分支只改 `paper/`。

**rules**（按路径加载）：`eval.md`（src/warden/eval/**、conf/eval/**）、`data.md`（src/warden/data/**、scripts/build_cache.py、splits/**）、`experiments.md`（conf/arm/**、conf/loss/**、src/warden/losses/**）、`paper.md`（paper/**）。

---

## 14. 多智能体分工与长程不偏离

智能体负责干活，你负责签字和把门。

| 子智能体 | 关键字段 | 可写路径 |
|---|---|---|
| lit-scout | tools: Read, Grep, Glob, WebSearch, WebFetch, Write；memory: project | `docs/lit/` |
| data-auditor（只在 Phase 0） | memory: project | `docs/data_audit.md`；冻结前的 `splits/` |
| implementer | isolation: worktree；skills: fairness-check | `src/warden/{losses,models,data}`、`conf/arm/`、`conf/loss/`、`tests/`（必须新增测试） |
| runner | permissionMode: dontAsk；只放行 Read 和指定的 Bash 命令 | `EXPERIMENT_LOG.md`、`results/` |
| metric-auditor | skills: metric-audit；只在 `.unlock/EVAL` 存在时工作（冻结前除外） | `src/warden/eval/`、`tests/golden/` |
| analyst | disallowedTools: Edit, Write | 无（报告输出到对话） |
| red-team | disallowedTools: Edit, Write；冷读 | 无（结论由主会话写进 handoff/） |
| writer | 只用生成的表 | `paper/` |

**任务卡**（`handoff/TASK-xxx.md`，模板在 `handoff/TEMPLATE.md`）：ANCHOR 条款、假设与门槛、验收命令、范围外、截止与交接。不挂 ANCHOR 就不开工。

| 频率 | 动作 | 谁 |
|---|---|---|
| 每个任务 | 新会话或 /clear；按任务卡开工；验收命令通过才算完成 | 主会话 + 子智能体 |
| 每天 | runner 回填 EXPERIMENT_LOG，失败的 run 也要记 | runner |
| 每周一 | 更新 PLAN.md 的本周任务卡 | 你 + 主会话 |
| 每周五 | drift-check；red-team 审本周结论；周报同步到 claude.ai Project；过一遍 ideas/INBOX | 子智能体出报告，你拍板 |
| 每月 1 日 | 查新（NOVELTY_LOG）；清理 CLAUDE.md 与自动记忆；核对 ANCHOR 三份副本的哈希 | lit-scout；你 |
| 每道门槛 | 你在 DECISIONS.md 签字 | 你 |

交叉模型审稿（可选）：只借 ARIS 的 auto-review 给 red-team 用，关掉 AUTO_PROCEED。

---

## 15. 记忆

只有第 1 层是真相，其余都是缓存。凡是"忘了会出错"的东西，都写进受版本控制的文件。

| # | 层 | 位置 | 放什么 |
|---|---|---|---|
| 1 | 核心文档 | 仓库根目录 | ANCHOR、PLAN、PREREG、DECISIONS、EXPERIMENT_LOG |
| 2 | CLAUDE.md | 仓库根目录（< 200 行） | 命令、受保护路径、任务卡格式；@PLAN.md |
| 3 | CLAUDE.local.md | gitignore | 服务器路径、W&B entity、个人习惯（模板：`CLAUDE.local.md.example`） |
| 4 | rules | `.claude/rules/` | 按路径加载的局部规则 |
| 5 | 自动记忆 | 本机 `~/.claude/projects/…/memory/` | Claude 从你的纠正中学到的习惯（不跨机器同步） |
| 6 | 子智能体记忆 | `.claude/agent-memory/<名字>/MEMORY.md`（进 git） | 看过的论文、反复出现的问题 |
| 7 | claude.ai Project | final project | ANCHOR 副本、计划索引、周报 |

ANCHOR 全文不通过 @ 导入（会占上下文），硬约束由 SessionStart hook 注入。每周五在会话里运行 /memory 审一次自动记忆。无人值守的集群任务可以设 `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`。本仓库里 `fate-research` 插件的 skill 由 hook 拦截；它的七阶段结构可以照搬，做成本项目的 warden-research 插件。

---

## 16. 工具与库

原则：训练和基础设施尽量用成熟库；指标自己写，再用社区库交叉核对。

- **必用**：Hydra、W&B、Optuna、timm、scipy.ndimage（SDF、形态学）、PiDiNet（C 臂边缘，离线缓存）、pytorch-grad-cam（P0）。
- **推荐**：Quantus（交叉核对 pointing game 与 Energy-in-Mask，版本锁定）、TorchCP（交叉核对 conformal，LGPL-3.0，只用于测试）、uv、Zotero + Better BibTeX。
- **A 类增补**：SAM 3（伪 mask）。
- **外部代码**：SL-CBM（Uzukidd/sl-cbm）、Rao Energy（sukrutrao/Model-Guidance）、Gradient Routing（kxcloud/gradient-routing）、PartImageNet（TACJu/PartImageNet）、PartImageNet++（HF lixiao20/PartImageNetPP）。PPC、ALIGN、CAMAL、AIM 未发现或未核实官方代码，按论文重实现。

---

## 17. Idea 流水线

1. **捕获**：一行写进 `ideas/INBOX.md`，不评判。
2. **写卡**：用 idea-card skill 生成 `ideas/cards/IDEA-xxx.md`。字段：观察到的现象、一句话机制、ANCHOR 条款、最近邻、最便宜的证伪实验、杀死条件、成本上限。
3. **沙盒**：在 `vibe/IDEA-xxx` 分支和独立 worktree 里做。限额：人力 ≤ 1 天，计算 ≤ 3 次 R18 run，或只用玩具图。只用 train/val。
4. **判决**：red-team 冷读后给出三种结论之一：杀死、存档到 parking_lot、晋升。杀死的卡片保留死因。
5. **晋升**：写 ADR，转成 PLAN.md 里的正式任务卡，用主线协议重跑。沙盒结果永远不进主表。

每周最多放 2 个想法进沙盒；G1–G3 前一周暂停沙盒。第一批卡片是 IDEA-001 到 IDEA-004：显式白化、多尺度、SL-CBM 即插即用、部件级 Gradient Routing。

---

## 18. 风险、pivot 与审稿攻击

| 风险 | 在哪里发现 | 应对 |
|---|---|---|
| B ≈ A 且 C5 ≈ A | G2 | 转为实证论文："边界何时无用"，C2–C5 剂量曲线 + 梯度冲突分析 + 抑制协议，投 AAAI 2028 / TMM |
| WARDEN ≈ C5 ≈ D3 | G2 | 机制论文："边界价值 = 环带，且可由 cosθ 预测" |
| C ≈ B | G2 | 这本身就是结论；用 C5 解释"价值不在部件特异性" |
| WARDEN ≈ A | G3 | 保留机制结论与 conformal 贡献；ICASSP 短文优先 |
| 小部件无收益 | Phase 2 | 这正是 P3 的预测，作为支持证据；配合 IDEA-002 |
| 缺席样本不足 | G0 | α 放宽到 0.1 或合并类别；在 PartImageNet 上做 conformal |
| polygon 太粗，q 普遍偏低 | G0 | 只保留 wheels / wings / beak / ears；PartImageNet 升为主数据之一 |
| 分类精度下降 | Phase 2 | 增大 K_f、降低 λ，报告 Pareto 前沿 |
| ViT 迁移失败 | Phase 5 | 写成 CNN-only 投 B 类，ViT 作为 limitation |
| 导师模型与自建版不一致 | 拿到代码后 | 两者都跑 Arm A，主结论以导师版为准 |
| 出现撞车论文 | 每月查新 | 强化理论与 conformal；red-team 重写差异化段落 |

**审稿攻击与回应要点**：
1. "只是 hard negative mining" → 用 D3 正面比较；贡献是零假设选择及其理论。
2. "只有 RIVAL10，有 ImageNet 泄漏" → PartImageNet / PIN++ / Pascal-Part + 从头训练 R18 的排序检验。
3. "高斯假设不现实" → 主定理是分布无关的。
4. "conformal 是平凡套用" → 贡献在零分布定义、Mondrian 可行性和 calibration-conditional 报告。
5. "增益来自多调了一个损失" → 等预算搜索、梯度范数匹配，C2/C3 用同样的损失形式。
6. "定位好不等于模型依赖该部件" → DR、选择性、部件噪声敏感度。
7. "CNN 过时" → DINOv2 迁移。
8. "边界 BCE 是稻草人" → 忠实的 HED 实现 + D2 + C4 剂量曲线 + §5.8 推导。
9. "mask 太贵" → SAM 3 伪 mask + q 加权。

---

## 19. 开跑前检查清单（Phase 0 后半段，12-10 至 12-20）

图例：✅ 本次配置已完成（仓库内）　⬜ 待你或后续任务完成

**文档与协议**
- ⬜ ANCHOR.md 三份副本哈希一致（仓库版目前是根据计划重建的，需要你用 Project 版逐字替换）
- ✅ DECISIONS.md 的 ADR-001 改名、ADR-002 新增 D3、ADR-003 采用 v2 协议（另有 ADR-004 冻结触发、ADR-005 定稿裁决）
- ⬜ PREREG.md 定稿：框架已写好，θ_p 表、部件列表、等价界待 Phase 0 数据填写
- ⬜ PREREG 打 tag prereg-v1 并上传 OSF
- ⬜ 与导师确认改名、D3、门槛，以及能否拿到内部 concept-filter 代码

**数据与指标**
- ⬜ RIVAL10 下载完成；提交 MANIFEST；原始数据设为只读（`scripts/manifest.py`、`scripts/verify_data.py` 已就绪）
- ⬜ 生成并冻结 `splits/rival10_v1.json`（`scripts/make_splits.py` 已就绪，四个子集无重叠的测试已写好）
- ⬜ `docs/data_audit.md`：模板与 `scripts/audit_masks.py` 已就绪，待在数据上运行
- ⬜ 缓存生成与 `cache/MANIFEST.json`
- ✅ 合成玩具图与金标准值；指标测试全部通过
- ⬜ 与 Quantus、SL-CBM 官方 C-IoU 交叉核对
- ✅ conformal 在 i.i.d. 模拟上重复 1000 次通过 ⬜ 与 TorchCP 结果一致
- ⬜ eval 打 tag eval-v1.0（EVAL_MANIFEST.json 的生成脚本已就绪）

**仓库与配置**
- ✅ protect-paths.sh 已用模拟输入测试（PREREG / eval 在 tag 后被拦，ANCHOR 始终被拦）⬜ 在真实会话里实测一次
- ✅ session-context.sh 已用模拟输入测试 ⬜ /compact 后实测
- ✅ permissions.deny 已写 ⬜ 实测
- ✅ CI 工作流已写 ⬜ 在一个故意违规的 PR 上验证
- ✅ uv.lock 已生成 ⬜ main 分支保护；W&B project；从干净环境复现 P0 单 seed

**智能体与记忆**
- ✅ `.claude/agents/` 下的 8 个定义
- ✅ fairness-check、metric-audit、prereg-guard、drift-check、lit-scout、idea-card 初版
- ✅ CLAUDE.md < 200 行 ⬜ 用 /context 确认已加载
- ✅ 本仓库通过 hook 拦截 fate-research skill ⬜ 如需彻底停用，到插件设置中关闭
- ⬜ ResearchRabbit 四个 collection 与 Zotero 同步；✅ NOVELTY_LOG 第一条记录

**签字**
- ⬜ 你在 DECISIONS.md 写下"Phase 0 完成，协议冻结"，并把本清单的结果同步到 claude.ai Project

---

## 附录 A：定稿裁决表（ADR-005）

| 冲突点 | v1 | 总报告 / v2 | 定稿 |
|---|---|---|---|
| 方法名 | FATE | SurroundNP | WARDEN（ADR-006） |
| 主骨干 / stride | R18 主；按 s_p 挂 layer3/4 | R50 主；统一 stride 16 | R50 主、R18 快速迭代；统一 stride 16；分层挂载改为消融 |
| 环带 | r = ρ·stride，无 guard | guard band g ≥ 1 | O = dil(M, g+r) \ dil(M, g)，默认 g = r = 1 格 |
| 部件数 / 通道 | 6–8 个部件，K_f 未定 | 11 × 4 + 468 = 512 | 总通道 512；P 由审计决定；K_f = 512 − 4P |
| 搜索预算 | 每臂 12 组 | 每臂 16 次 Optuna | 16 次 |
| seed | 主表 5（可升 10） | 主比较 10，其余 5 | 关键 6 臂 × R50 用 10 个，其余 5 个，试错 3 个 |
| 假设编号 | H1 B>A … H6 分类 | H1 WARDEN>A … H6 conformal | 定稿 H1–H7（§3）。映射：v1 H1→H1，H2→H2，H3→H4，H4→H5，H5→H6，H6→H7；总报告 H1→H3，H2→H1，H3→H2，H4→H6，H5→H4，H6→H5+H7 |
| 阶段日期 | G1 01-10、G2 01-31 | G1 01-17、G2 02-14 | 采用总报告；Phase 4–6 重新排期，保证 NeurIPS 最早截稿 05-03 |
| G0 门槛 | ≥6 部件（n ≥ 19 且 s ≥ 1） | ≥8 部件 n ≥ 19 | ≥6 部件同时满足两条（目标 8 个） |
| PREREG 时间 | Phase 1 结束前 | Phase 1 开跑前 | 开跑前 |
| θ_p 估计 | 在 Arm A 特征上 | 在冻结预训练特征上 | 事前用冻结特征（预注册）；训练后的 θ_p 另报 |
| pointing 容差 | 8 px | 15 px | 15 px（pointing game 的标准设置） |
| BF 容差 | d | 2 px | 2 px |
| 效应量 | Cliff's δ | 配对 Cohen's d | 图像级 Cliff's δ + seed 级 Cohen's d |
| 指标代码目录 | src/fate/metrics | src/warden/eval（冻结） | src/warden/eval |
| B 类保底 | AAAI 2028 / TMM | Pattern Recognition / ICASSP 2028 | A 类被拒后转 AAAI / ICLR / TIP / TMM；B 类保底为 ICASSP 2028 短文 / Pattern Recognition |
| 冻结 hook 时机 | — | 一律拦截 | 按 tag 触发（ADR-004） |
| 停用 fate-research | 建议停用 | 停用 | 用 Skill hook 在本仓库拦截 |

## 附录 B：待核实事项

- 2026 年的近邻工作多为 arXiv 预印本，结论和数字可能变化。
- 所有截稿日期都来自第三方预测或往年推算。
- Pattern Recognition 的 CCF 第七版等级未核实。
- 以下基线的代码链接未核实：ICNN、CBM、ProtoPNet、PIP-Net、LCBM、CAMAL、PPC。
- Part Specificity 的精确定义以 Aniraj 2026 原文为准。
- C-IoU 以 SL-CBM 官方实现为准。
- θ_p、s_p、n_p 和各项门槛的数值（s ≲ 3.5、n_p ≥ 19）都要用 Phase 0 的数据确认。
- 查新约 10 次检索加一轮 ResearchRabbit，不是系统综述；投稿前要系统扫 2025–2026 年的顶会论文集。
