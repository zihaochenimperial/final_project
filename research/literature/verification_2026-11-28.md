# 公式与事实核对（2026-11-28，对照 arXiv 原文 PDF）

核对方式：从 arxiv.org 下载 PDF，用 pdftotext 提取，逐条对照原文。状态：✅ 与原文一致；⚠️ 一致但有需注意之处；❌ 与报告/笔记不符。

| 项 | 原文出处 | 原文内容 | 状态 / 对报告的影响 |
|---|---|---|---|
| HED 类别平衡 BCE | Xie & Tu 2015, arXiv 1504.06375, Eq.(2) | ℓ = −β Σ_{j∈Y+} log Pr(y_j=1) − (1−β) Σ_{j∈Y−} log Pr(y_j=0)，β = \|Y−\|/\|Y\| | ✅ 公式一致。⚠️ 原文正文把 Y−/Y+ 写成"edge and non-edge, respectively"，与公式相反，是原文笔误；按公式，Y+ 为边缘像素，权重 β（非边缘占比）大 |
| Boundary loss | Kervadec et al., arXiv 1812.07032, Eq.(5)(6) | L_B(θ)=∫_Ω φ_G(q) s_θ(q) dq，φ_G = −D_G（内部）/ +D_G（外部）；总损失 L_R + αL_B | ✅。笔记里"README 常数 α=0.01 vs 逐 epoch 调度"的矛盾已解决：原文比较了常数、递增、再平衡 (1−α)L_R+αL_B 三种策略，递增/再平衡从 α=0.01 起每 epoch +0.01。报告 M5/G6"距离加权远场泄漏"的解读与该定义一致 |
| Network Dissection 阈值 | Bau et al., arXiv 1704.05796 | P(a_k > T_k) = 0.005；IoU_{k,c} > 0.04 判为检测器 | ✅ |
| ICNN 滤波器损失 | Zhang et al., arXiv 1710.00935, Eq.(1)(2) | Loss_f = −MI(X;T)；模板集 {T−, T_μ1…T_μn²}；p(T_μ)=α/n²，p(T−)=1−α；p(x\|T)=exp(tr(x·T))/Z_T | ✅。负模板 T− 对应"部件缺失时不响应" |
| Boundary IoU | Cheng et al., arXiv 2103.16562 | \|(G_d∩G)∩(P_d∩P)\| / \|(G_d∩G)∪(P_d∩P)\|，d 为边界带像素宽度 | ✅；d 过小会严重惩罚轻微错位，d 需与掩码噪声尺度匹配 |
| Gated-SCNN 双任务正则 | Takikawa et al., arXiv 1907.05740, Eq.(6) | L = λ4 Σ_{k,p} 1_{s_p} [ŷ_pk log p(y_pk\|r,s)]，1_s: s > thrs，thrs = 0.8 | ✅（只核对了这一项；另一项"分割梯度幅值与边界一致"的公式未逐字核对） |
| RIVAL10 规模与划分 | Moayeri et al., arXiv 2201.10766, 附录 | 26,484 张（21,178 train / 5,308 validation）；112,707 个正属性（约 4.26/图） | ✅。官方只有两份；论文称 validation，代码里叫 test。我们需另从 train 划出 val |
| RIVAL10 标注完整性 | 同上 | 每张图都有 18 个属性的**完整**二值标签（不是部分标签）；每个正属性一张掩码，外加整物体掩码 | ✅ **关键**：缺失标签可信，"部件缺失时误响应"指标成立 |
| RIVAL10 标注质量 | 同上 | AMT；资格测试 20 张，precision/recall ≥ 0.75；分割每个 $0.1，约 30–45 秒 | ✅。⚠️ 掩码很可能较粗，边界质量分析（RQ4）是必需的，不是可选项 |
| Leavitt & Morcos | arXiv 2003.01262（ICLR 2021） | 正则化**增大**类选择性，在所有模型和数据集上都显著降低测试精度；类选择性"neither sufficient nor strictly necessary" | ✅。⚠️ 新风险：强化选择性可能有精度代价。类选择性≠部件选择性，但 P5 防伤害指标必须保留 |
| Raman et al. CBM locality | arXiv 2401.01259v5（2025-06） | 研究 CBM 是否只用相关特征（locality） | ⚠️ 论文存在；录用会议仍未核实 |

## 撞车检索（arXiv API，2026-11-28）
- 查询：`"boundary supervision" + interpretab* + part*`、`interpretable + filters + boundary + part*`、`RIVAL10`、`"part-selective"`、`concept + localization + boundary + supervision`。
- 结果：没有找到用边界监督训练可解释部件滤波器的论文；摘要中提到 RIVAL10 的只有 3 篇（原文、2209.07592、2503.17416）。
- 局限：arXiv 检索粒度粗；Semantic Scholar 无 API key 时返回 429，没检索成；CVF/OpenReview 全文没有检索。**仍不能写原创性声明。**
