# 前沿机制与数学工具：用于"边界监督下的部件选择性 CNN 滤波器"的新方法候选（2019–2026）

> 服务锚点：RESEARCH_ANCHOR §2 的 RQ1–RQ5。本文件只是**文献与推导笔记**，不含任何实验结果；所有"预测"都是**未运行**的假设。
> 引用核实标记：**[V]** = 本会话用网络检索核实了题目/作者/出处（附链接）；**[M]** = 凭记忆给出，本会话**未核实**，使用前须用 `lit-review` 核对（汇总在最后一节 Gaps）。
> 推测性标记：**[推测]** = 机制或论证本身尚无文献/实验支持，只是推导得出的可检验假设。
> 记号：特征图 F∈R^{C×H×W}；部件 p 的滤波器响应 a_p(x)∈[0,1]（或 logit z_p）；区域掩码 m_p=1_{Ω_p}；外法向 n；符号距离 φ_p（内负外正）；边界带 B_δ={x: |φ_p(x)|<δ}；外环 Ring_p={x: 0<φ_p(x)<δ}。

---

## 问题一：区域监督与边界监督在数学上是什么关系？边界到底额外提供了什么信息？（几何 / PDE 家族）

### Takeaway
在分布意义下 ∇1_Ω = −n·δ_∂Ω，于是"带方向的边界监督"（梯度/法向匹配）在连通区域上**可以通过 Poisson 方程恢复区域监督（相差一个常数）**，在频域上它等价于给区域损失加 |ω|² 的权重（H¹ 范数）；"不带方向的边界监督"（HED 式的边缘图 BCE）只约束过渡发生的位置；而 Kervadec 的 boundary loss 实际上是"按到边界距离加权的区域误差"，主要惩罚**远离部件的误响应**，不强调边界带本身。由此可推出一个对 RQ1/RQ4 很关键的混杂：R+B 的增益可能只是"对小部件重新加权"，因此需要一个**按面积/周长重新加权的区域对照臂**。

### Cited Findings
- Kervadec 等的 boundary loss 用一个以 GT 边界为基准的符号距离图 φ_G（区域内为负），把网络 softmax 输出与 φ_G 做积分，从而把形状空间上的非对称 L2 距离写成区域积分，避免在轮廓点上做局部微分计算；动机是高度不平衡分割中各类区域损失可相差数个量级；须与区域损失合用。MIDL 2019 / Medical Image Analysis 2021，代码 LIVIAETS/surface-loss — [V] [arXiv 1812.07032](https://arxiv.org/abs/1812.07032v4)；[PMLR](https://proceedings.mlr.press/v102/kervadec19a.html)
- Kim & Ye 指出神经网络 softmax 输出与 Mumford–Shah 泛函中的特征函数相似，因此可把 Mumford–Shah 泛函直接当损失训练网络，支持半监督/无监督分割，IEEE TIP 29:1856–1866 (2020) — [V] [arXiv 1904.02872](https://arxiv.org/abs/1904.02872v2)；[dblp](https://dblp.org/rec/journals/tip/KimY20)
- Active Boundary Loss（AAAI 2022，非 CVPR）在端到端训练中显式鼓励预测边界与 GT 边界对齐，用相邻像素 KL 散度来识别预测边界像素，并与 Lovász-softmax 合用；报告 boundary F-score 与 mIoU 提升 — [V] [arXiv 2102.02696](https://arxiv.org/abs/2102.02696)；[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/20139)
- clDice 在分割与其（形态学）骨架的交上计算相似度，作者证明它在二维/三维二值分割上保持同伦等价意义下的拓扑；可微版本 soft-clDice 用标准池化做软骨架化 — [V] [arXiv 2003.07311](https://arxiv.org/abs/2003.07311)
- Boundary IoU 的论证：Mask IoU 中内部像素数随物体尺寸平方增长，而边界像素只线性增长，因此 Mask IoU 对边缘误差不敏感；Boundary AP 对大物体边界质量显著更敏感；官方 API 在 bowenc0221/boundary-iou-api — [V] [arXiv 2103.16562](https://arxiv.org/abs/2103.16562)；[API](https://github.com/bowenc0221/boundary-iou-api)

### Inferences

#### G1. 散度定理耦合与 Sobolev（H¹）分解：边界监督 = 高频加权的区域监督 【分析工具，非推测；对照设计建议】
- **核心等式**：对 C¹ 边界的 Ω，任取光滑向量场 v，有 ∫1_Ω ∇·v = ∮_{∂Ω} v·n ds，因此分布导数 ⟨∇1_Ω, v⟩ = −∮ v·n ds，即 **∇1_Ω = −n δ_∂Ω**。高斯平滑后 ∇(G_σ*1_Ω)(x) = −∮ G_σ(x−y) n(y) ds(y)：梯度集中在宽 ~σ 的带内、指向内侧。
- **频域等价**（Parseval）：‖∇(a−m)‖² = ∫|ω|² |â(ω)−m̂(ω)|² dω/(2π)²。所以混合损失 λ₀‖a−m‖² + λ₁‖∇(a−m)‖² = ∫(λ₀+λ₁|ω|²)|â−m̂|²，即 H¹ 范数。
- **尺寸依赖的推导**：对平滑后的部件掩码，‖m_σ‖² ≈ 面积 A，‖∇m_σ‖² ≈ 周长 P·∫g_σ(t)²dt = P/(2√π σ)。比值 ‖∇m‖²/‖m‖² ≈ P/(2√π σ A) ∝ 1/(rσ)（半径 r 的近圆部件）。**固定 λ₁ 时，边界项对小部件的相对权重按 1/r 增长。**
- **对研究的含义（RQ1/RQ4 混杂）**：若 R+B 在小部件上更好，可能只是因为它隐式地放大了小部件的损失权重，而不是边界"内容"。建议冻结协议时增加对照臂 **R-rw**：区域损失按 w_p = 1 + λ₁·P_p/(2√π σ A_p) 逐部件重加权（与 R+B 的有效权重匹配）。只有 R+B 胜过 R-rw，才能说边界内容本身有价值。
- **代价**：分析零成本；R-rw 臂与 R 同成本。
- **最近先行工作**：Boundary IoU 的面积/周长缩放论证 [V]（上面链接）；H¹/梯度损失在图像复原中常见（未指明具体文献）。我**没有找到**把 R vs R+B 的差异写成 Sobolev 重加权并据此设计重加权对照臂的工作（检索有限，见 Gaps）。
- **RIVAL10 测试**：对 11 个局部部件计算 A_p、P_p 的分布；训练 R、R-rw、R+B 三臂，按部件面积分箱比较 IoU/Boundary IoU/缺失误报率。

#### G2. Poisson / 梯度域一致性损失（带方向法向监督）【推导严格；作为方法是新组合】
- **损失**：L_grad = Σ_p ∫ |∇a_p − g_p|² dx，其中 g_p = ∇(G_σ*m_p) = −G_σ*(n δ_∂Ω_p)（由 GT 掩码算出，带方向）。
- **定理（经典）**：其 Euler–Lagrange 方程为 Δa_p = ∇·g_p（Neumann 边界条件），连通域上解唯一到一个加性常数，故 a_p = m_{p,σ} + c。常数 c 由"缺失图像上 a_p≡0"或一个很弱的区域项固定。
- **保证的性质**：(i) 带方向的边界监督**信息上包含**区域监督；(ii) 不带方向的版本（只匹配 |∇a| 或边缘图）对 a→1−a 不变、对每个连通分量内的常数偏移不变，信息上严格弱于区域监督。这给 RQ3（"互补还是冲突"）一个可证的答案框架：**方向化边界项与区域项方向一致（同一最小点），差别只在条件数/频率权重**；非方向化边界项与区域项可能有不同的最小点集合。
- **代价**：一次 Sobel/中心差分，O(HW)。
- **最近先行工作**：Poisson image editing（Pérez 等 2003）[M]；Kervadec boundary loss [V]。
- **RIVAL10 测试**：R+B_oriented vs R+B_unoriented（HED 式 BCE）在同一边界像素预算下对比；预测（未运行）：oriented 更稳定、与 R 梯度余弦更高（见 M1）。

#### G3. 符号距离软目标与"边界噪声下的概率目标"Φ(−φ/σ) 【推导严格，用法新】
- **推导**：设真实边界相对标注边界沿法向偏移 ε ~ N(0, σ_a²)（局部曲率半径 ≫ σ_a 时成立）。点 x 的标注符号距离为 φ(x)（外正），它在真实部件内当且仅当 φ(x) < ε，故 P(x∈Ω_true) = P(ε>φ) = **Φ(−φ(x)/σ_a)**。期望边界密度 = N(φ; 0, σ_a²)。
- **含义**：(i) "边界带宽"不应是随意的超参，而应等于标注噪声尺度 σ_a；(ii) 对软目标用 BCE 是适当评分规则（proper scoring rule），最优预测即上式；(iii) 区域与边界由同一个 φ 统一，一个目标同时给出区域（符号）和边界（零水平集）。
- **σ_a 估计**：用多个边界提取方式（形态学梯度 vs SAM 精修 vs 多边形）的偏差，或掩码与图像梯度峰的距离分布估计，逐部件给 σ_a（服务 RQ4 边界质量分析）。
- **最近先行工作**：Kervadec 的 φ_G [V]；SDF 回归（如 Xue 等 AAAI 2020 "Shape-aware organ segmentation by predicting signed distance maps"）[M]。
- **RIVAL10 测试**：人为对掩码施加已知 σ 的法向扰动（形态学膨胀/腐蚀随机组合），检验 Φ(−φ/σ) 目标是否比硬边界目标对扰动更稳健——直接回答 RQ4 "边界质量"。

#### G4. 特征空间 Chan–Vese / Mumford–Shah 部件能量 【已有先行，扩展到部件滤波器为新用法】
- **能量**：E_p(a_p) = ∫ a_p |F(x) − c_in|² + (1−a_p)|F(x) − c_out|² dx + ν·TV(a_p)，c_in、c_out 为响应加权的特征均值（闭式更新）。只在部件包围框或 B_δ 内计算以免背景主导。
- **鼓励的性质**：响应把特征空间二分为"部件内 vs 紧邻外部"，TV 项（共面积公式下 = 各水平集周长积分）惩罚碎裂边界。
- **代价**：O(CHW)，每部件一次。
- **最近先行工作**：Kim & Ye 2020 [V]。区别：他们在图像强度上分割；这里作用在中层特征上、且约束的是**单个可解释滤波器**。
- **RIVAL10 测试**：作为 R 的附加项（不用边界标签）——注意它本身是"无标签边界先验"，是 R+E 之外的第三种对照的候选。

#### G5. 可微形态学"同一算子"边界损失（含细长部件的软骨架）【实用、低风险；关键设计点】
- **构造**：soft_erode(u) = −maxpool_k(−u)；边界算子 B(u) = u − soft_erode(u)（形态学内梯度）。损失 L_B = BCE_balanced(B(a_p), B(m_p))，**同一个 B 作用在预测和 GT 上**。
- **关键设计论点**：若像 HED 那样另设边缘头，边界信息可能全被边缘头吸收、部件滤波器本身不变——那 R+B 检验的就不是"部件滤波器是否更选择性"。**边界损失必须施加在部件滤波器自身响应（或其固定可微变换）上。**建议写入协议的 DECISIONS。
- 细长部件（tail、long-snout、legs 类）可加 soft-clDice 约束连通性 [V clDice]。
- **代价**：几次 3×3 池化。
- **RIVAL10 测试**：比较"边界头"与"同一算子"两种实现在部件滤波器 IoU 上的差别；前者若无增益，说明增益不进入滤波器。

#### G6. 距离加权泄漏项（Kervadec 损失的再解读）作为"误响应"专用项 【推导严格】
- **推导**：对二值 s=1_S，L(s)=∫φ_G s = ∫_S φ_G；L(1_G)=∫_G φ_G。于是 L(1_S) − L(1_G) = ∫_{S∖G}|φ_G| + ∫_{G∖S}|φ_G|，即**按到边界距离加权的对称差**：边界附近的误差几乎不罚，远处的误响应重罚。
- **含义**：它与 HED 式边界带 BCE 的空间权重恰好相反。"boundary supervision"至少有两种相反的操作化，协议必须明确选哪一种。G6 直接针对 §4 的"部件缺失/远处误响应"。
- **RIVAL10 测试**：评估"远场误响应质量"指标 Σ_{φ>2δ} a_p / Σ a_p，比较 HED 带损失与 G6。

---

## 问题二：信号处理家族（匹配滤波 SNR、LCMV 修复、可转向/正交滤波、相位、Wiener、散射先验）

### Takeaway
把"部件滤波器 vs 紧邻外环"的区分写成 Fisher/匹配滤波 SNR 最大化，闭式解 w ∝ (Σ_ring+λI)^{-1}(μ_in−μ_ring) 正是带对角加载的单约束 MVDR，可以替代不稳定的 LCMV；LCMV 的不稳定可由协方差秩亏（批大小 < 通道数）与部件特征签名近共线两点解释，梯度经矩阵逆按条件数平方放大。方向（结构张量）与局部相位（单演信号）是边界相对区域**唯一新增**的可测信息，可分别做损失与诊断，后者能区分"区域型滤波器"（边界处阶跃）与"边缘型滤波器"（边界处脊线）——正好对应 RQ2。

### Cited Findings
- Stankovic & Mandic 的教程论证 CNN 的卷积步骤相当于匹配滤波器，检查输入中是否含预定义特征，并据此讲解池化、零填充、降维以及反向传播 — [V] [arXiv 2108.11663](https://arxiv.org/abs/2108.11663v3)
- Li、Zhao、Stankovic、Mandic 的 "Demystifying CNNs for Images by Matched Filters" 用匹配滤波解释卷积–激活–池化链 — [V] [arXiv 2210.08521](https://arxiv.org/abs/2210.08521v1)
- Concept Whitening 用"批白化 + 旋转矩阵"替换一个 BN 层，使潜空间坐标轴对齐预定义概念，作者称替换后识别精度与原模型相当（Nature Machine Intelligence 2020, 2:772–782）— [V] [arXiv 2002.01650](https://arxiv.org/abs/2002.01650v5)；[NMI](https://www.nature.com/articles/s42256-020-00265-z)

### Inferences

#### S1. 外环匹配滤波 SNR（Fisher）损失：用"紧邻外部"当噪声模型 【方法新组合；推导严格】
- **目标**：对部件 p 的读出/滤波器方向 w（或 1×1 卷积权重），最大化
  J_p(w) = (wᵀ(μ_in − μ_ring))² / (wᵀ(Σ_ring + λI)w)，
  μ_in、μ_ring 为部件内部与外环 Ring_p 的特征均值，Σ_ring 为外环特征协方差。
- **闭式解**（Cauchy–Schwarz）：w* ∝ (Σ_ring+λI)^{-1}Δμ，J* = Δμᵀ(Σ_ring+λI)^{-1}Δμ（Mahalanobis² = d′²）。即单约束 MVDR + 对角加载。
- **作为损失**：L_SNR = −log J_p(w_p)，w_p 为可训练部件滤波器；梯度对 Σ 只经过一次线性求解（Cholesky），λ>0 时始终良态。
- **为什么区别于区域监督**：区域 BCE 的"负样本"是所有背景（多数与部件差异巨大），对紧邻外部的区分几乎不施压；S1 的噪声模型就是外环，因此直接优化 §1 原文"distinguish those parts from surrounding structures"。
- **诊断用法（零训练成本）**：对任一训练好的模型算 d′_ring(p) 与 d′_bg(p)（远背景）。预测（未运行）：R+B 应专门提高 d′_ring，R+E 不应。这是 RQ1/RQ2 的机制层证据。
- **最近先行工作**：Fisher LDA、匹配滤波（经典）；Stankovic & Mandic 2023 [V]。没检索到"用部件外环做噪声协方差"的工作（检索有限）。

#### S2. 正则化/软约束 LCMV（内部想法 1 的修复）【推导严格】
- **原式**：w_p = R^{-1}C(CᵀR^{-1}C)^{-1}e_p。
- **不稳定的两条原因（可证）**：(i) R 由批内 N 个特征向量估计，N < C（如 C=512）时 rank(R) ≤ N，R 奇异；(ii) 部件签名 c_p 近共线（如 ears 与 floppy-ears、colored-eyes 常共现，签名相似）时 Gram 矩阵 G = CᵀR^{-1}C 的最小特征值 λ_min(G)→0，‖w‖ ∝ 1/λ_min(G)；而 d(R^{-1}) = −R^{-1}dR R^{-1}，梯度放大 ~κ(R)²。
- **修复 1（软约束闭式解）**：min_w wᵀRw + γ‖Cᵀw − e_p‖² ⇒ 2Rw + 2γC(Cᵀw−e_p)=0 ⇒ **w = γ(R + γCCᵀ + δI)^{-1}C e_p**。γ→∞、δ→0 时回到 LCMV；任意 δ>0 可逆。
- **修复 2**：R 用 EMA + Ledoit–Wolf 收缩，并对 R 做 stop-gradient（把波束形成器当作对冻结特征每 k 步重拟合的读出，而不是穿过逆矩阵反传）。
- **修复 3**：签名矩阵 C 先在部件间做正交化/白化（类似 Concept Whitening [V] 的思路），保证 κ(G) 有界。
- **最近先行工作**：鲁棒 Capon / 对角加载（Carlson 1988；Li, Stoica & Wang 2003）[M]；可微优化层 OptNet（Amos & Kolter 2017）[M]。
- **RIVAL10 测试**：记录训练中 κ(R)、κ(G)、‖w‖ 的轨迹，验证不稳定是否由上述两条之一触发（这是 FATE 时期失败的复盘，可直接给出负结果的解释）。

#### S3. 结构张量 / 可转向滤波器的方向一致性损失 【新组合】
- **损失**：在边界带内 L_ori = Σ_{x∈B_δ} w(x)[1 − (n(x)ᵀ∇a_p(x))² / (|∇a_p(x)|² + ε)]（无符号）；带符号版 L_ori^± = −Σ n̂ᵀ(−∇a_p)/|∇a_p|（要求梯度指向内部）。可用结构张量 J = G_ρ*(∇a∇aᵀ) 的主特征向量代替 ∇a 以抗噪。
- **为什么**：由 G1/G2，方向是边界相对区域的新增信息；而通用图像边缘（R+E）的方向与部件法向只在部件轮廓处一致，在部件内部纹理边缘处不一致——因此 L_ori 是"部件特定"的。
- **扩展**：用可转向基（导数高斯 G_x, G_y 或 E(2) 等变卷积）实现最后一层部件头，使方向可解析地读出。
- **最近先行工作**：Freeman & Adelson 1991 steerable filters [M]；Harmonic Networks（Worrall 2017）[M]；E(2)-CNN（Weiler & Cesa 2019）[M]；Canny 最优阶跃检测（导数高斯）[M]。
- **代价**：O(HW)。

#### S4. 单演信号局部相位：区分"区域型"与"边缘型"滤波器 【[推测]，但诊断定义精确】
- **定义**：对响应 a 先带通（log-Gabor），Riesz 变换 R a = F^{-1}{−iω/|ω| · â}；局部相位 θ(x) = atan2(|R a_bp|, a_bp)。理想阶跃边缘处 θ=±π/2，理想线（脊）处 θ=0 或 π。
- **诊断**：在 GT 部件边界上统计 θ 的分布。希望的部件滤波器是"区域型"——跨边界呈阶跃，θ≈π/2；被通用边缘污染的滤波器是"边缘型"——在轮廓上出现脊线，θ≈0。该统计**对对比度不变**，不受滤波器幅度标定影响。
- **损失版本（推测）**：L_phase = Σ_{x∈∂Ω} (cos θ(x))²。
- **对 RQ2 的意义**：R+E 的典型失败模式是滤波器学会在边缘上点亮；S4 可量化这一点，比单看 IoU 更有区分力。
- **最近先行工作**：phase congruency（Kovesi 1999）[M]；monogenic signal（Felsberg & Sommer 2001）[M]。

#### S5. 固定散射/Gabor 前端 + "边缘可解释方差"诊断 【诊断严格；架构版为推测】
- **诊断**：用固定的小波散射一阶系数 S₁(x)（或 Canny/Sobel 能量）作为"通用边缘基"，对每个部件滤波器在部件外区域回归 a_p ≈ βᵀS₁，报告 R²_edge(p)。R²_edge 高 = 滤波器在部件外主要追随通用边缘（误响应来源）。
- **架构版**：把前几层固定为散射/Gabor（通用边缘已被固定层"占用"），只学高层部件滤波器；预测（未运行）：R+E 的边际价值会下降，从而更干净地分离 RQ2。
- **最近先行工作**：Oyallon 等 hybrid scattering networks（2017）[M]；Mallat 散射变换 [M]。

#### S6. Wiener 最优边界目标宽度 【推导严格，与 G3 合并使用】
- 把标注边界看成真实边界经点扩散 h（宽 σ_a）后加噪：Wiener 最优目标在频域为 Ĥ*M̂/(|Ĥ|²+N/S)。对高斯 h，等价于"按 SNR 选带宽的高斯边界带"。结论与 G3 一致：带宽应由估计的标注噪声决定，而非固定 1–2 像素。

---

## 问题三：注意力与架构家族（部件查询、槽竞争、沿轮廓注意力、原型记忆、分辨率）

### Takeaway
把部件滤波器重写为"部件查询 q_p 与特征键的点积"后，softmax 注意力就是 Gibbs 化的匹配滤波；但 softmax 强制总质量为 1，部件缺失时必然产生误响应——加一个可学习的"空键/汇点"后，图像上的注意力总质量恰好等于 σ(LSE(s) − b)，即同一个量同时给出定位图与存在概率。槽式跨部件归一化天然惩罚部件间重叠；小部件消失可用采样条件 d/s ≥ 2 解释并用高分辨率分支修复。

### Cited Findings
- Mask2Former 的核心组件是 masked attention：把交叉注意力限制在每个预测掩码覆盖的区域内；同一模型处理全景/实例/语义分割，报告 COCO 全景 57.8 PQ、COCO 实例 50.1 AP、ADE20K 57.7 mIoU（CVPR 2022, 1290–1299）— [V] [arXiv 2112.01527](https://arxiv.org/abs/2112.01527)；[CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html)
- Slot Attention 把 CNN 等感知特征映射为一组可交换的槽，通过多轮注意力竞争绑定到物体；点积注意力系数**在槽之间归一化**；输出对槽的置换不变（NeurIPS 2020, 11525–11538）— [V] [NeurIPS](https://papers.nips.cc/paper/2020/hash/8511df98c02ab60aea1b2356c013bc0f-Abstract.html)；[ar5iv](https://ar5iv.arxiv.org/html/2006.15055)
- PDiscoNet 只用图像级类别标签发现部件，先验要求部件可判别、紧凑、彼此不同、对刚性变换等变、且至少在部分图像中激活；另加 part-dropout 与部件特征调制防止单一部件主导分类；ICCV 2023，代码 robertdvdk/part_detection — [V] [arXiv 2309.03173](https://arxiv.org/abs/2309.03173)；[CVF](https://openaccess.thecvf.com/content/ICCV2023/html/van_der_Klis_PDiscoNet_Semantically_consistent_part_discovery_for_fine-grained_recognition_ICCV_2023_paper.html)
- "Hopfield Networks is All You Need"：transformer 注意力是连续态现代 Hopfield 网络的更新规则；能量极小有三类（全局平均、子集平均的亚稳态、单模式不动点）；可存储随维数指数多的模式、一步检索；PyTorch 层 ml-jku/hopfield-layers（ICLR 2021）— [V] [arXiv 2008.02217](https://arxiv.org/abs/2008.02217)
- 项目内已有发现：224 输入、14×14 特征图上直径不足一个特征格的部件 100% 消失 — 见 `RESEARCH_ANCHOR.md §3` 引用的 `results/small_part_vanish.md`（项目内部，非外部文献）

### Inferences

#### A1. 部件查询掩码交叉注意力 + 空汇点（null sink）：定位与识别统一 【推导严格；用于可解释部件滤波器是新用法】
- **形式**：s_p(x) = q_pᵀk(x)/√d（k(x)=W_k F(x)，q_p 即"部件滤波器"），训练时加掩码先验偏置 s̃_p(x) = s_p(x) + log(ε + m̃_p(x))（m̃_p 为 Φ(−φ/σ) 软掩码，G3），测试时用上一层预测掩码（Mask2Former 式 [V]）。
- **空汇点**：A_p(x) = exp s_p(x) / (e^{b_p} + Σ_y exp s_p(y))。则图像上总注意力质量 Σ_x A_p(x) = 1/(1+e^{b_p − LSE_x s_p(x)}) = **σ(LSE(s_p) − b_p)**。
- **保证**：(i) 部件缺失时注意力可以全部流向汇点，不被迫在图像上"找个地方亮"（标准 softmax 做不到）；(ii) 存在概率就是 LSE 池化的匹配滤波得分过一个 sigmoid——可直接用部件存在标签做 BCE 监督，同一个 q_p 同时承担定位与识别（§4 两个主指标），**且缺失误报有显式控制项 b_p**。
- **边界门控变体**：s̃_p 加 −β·relu(φ_p(x)−δ)，只惩罚外环以外的注意力（与 G6 一致）。
- **代价**：O(P·HW·d)，P≈11，可忽略。
- **最近先行工作**：DETR no-object 类 [M]；ViT registers（Darcet 等 ICLR 2024）与 attention sinks（Xiao 等 2023）[M]；Mask2Former [V]。
- **RIVAL10 测试**：比较"普通 softmax 部件注意力"与"带汇点"在缺失部件图像上的误报率（阈值在 val 定）。

#### A2. 槽式跨部件竞争（含背景槽）【已有先行；与边界监督结合为新】
- **形式**：A(x)=softmax_p(s_p(x))（**在部件维**归一化，含背景槽 p=0），使 Σ_p A_p(x)=1。
- **性质**：像素级划分 ⇒ 部件间响应重叠被结构性禁止；两个槽的"决策边界" {x: s_p=s_q} 就是预测的部件边界，可以直接用 GT 边界监督其位置（边界监督作用在竞争界面上，而不是额外的边缘图）。
- **风险**：RIVAL10 的部件可重叠（如 ears 与 floppy-ears 是层级关系），硬划分不合适——需要把层级属性合并或用多标签版（sigmoid + 重叠惩罚）。
- **最近先行工作**：Slot Attention [V]；PDiscoNet [V]；SCOPS（Hung 等 CVPR 2019）[M]。

#### A3. 沿法向剖面的"轮廓轴向注意力"/一维匹配滤波 【[推测]】
- **形式**：在 GT（训练）或预测（测试）轮廓上采样 K 个点，每点沿法向取长 L 的特征剖面 F(x_k + t n_k)，t∈[−L/2, L/2]；对剖面做 1D 卷积/注意力，监督目标为阶跃 Φ(−t/σ)。
- **性质**：一维剖面上，加性白噪声下阶跃的最优检测器是导数高斯（Canny 判据）；这把"边界监督"变成严格的 1D 匹配滤波问题，与 Stankovic–Mandic 框架完全同构。
- **最近先行工作**：Active Shape Models 的灰度剖面模型（Cootes 1995）[M]；Deep Snake（Peng 等 CVPR 2020）[M]。
- **代价**：中等（grid_sample）。主要用作诊断"跨边界剖面形状"。

#### A4. 现代 Hopfield / 原型部件记忆 【已有先行；诊断价值较大】
- **形式**：每部件存 M 个原型 ξ_{p,j}；检索 ξ_new = Ξ softmax(β Ξᵀ f(x))。部件响应 a_p(x)=max_j β ξ_{p,j}ᵀ f(x)（ProtoPNet 式）。
- **性质**：Ramsauer 等的能量分析 [V] 表明温度 β 决定检索落在单模式不动点还是"亚稳态（多个模式平均）"；亚稳态 = 混合部件/部件+背景 ⇒ 可作为"误响应风险"的量化指标。边界监督可直接作用于原型：要求外环特征到原型的最大相似度 < 内部（margin）。
- **最近先行工作**：ProtoPNet（Chen 等 NeurIPS 2019）[M]；Hopfield [V]。

#### A5. 分辨率/采样条件与高分辨率部件头 【推导简单，必要的工程前提】
- **条件**：部件直径 d（输入像素）、特征步长 s。部件内部与边界要在特征格上可分，至少需要 d/s ≥ 2（否则内部格与边界格重合，边界目标退化为整块掩码；d<s 时可能完全消失，与项目已有发现一致）。对 224 输入、s=16，需 d ≥ 32 px。
- **建议**：部件头接 FPN/上采样到 s=4 或 8 的特征；或 dilated 最后一级（保持感受野、减小步长）。边界损失必须在满足条件的分辨率上计算，否则 R+B 对小部件"无效"并非方法无效。
- **最近先行工作**：FPN（Lin 2017）、HRNet（Sun 2019）、deformable conv（Dai 2017）[M]。

---

## 问题四：最优传输、信息论与统计家族

### Takeaway
不平衡 OT（KL 松弛边缘）在部件缺失（目标质量为 0）时自动退化为"响应总质量的 L1 惩罚"，在部件存在时给出跨不相交支撑也不消失的传输梯度，是把"定位 + 缺失误报"写进一个损失的少见工具；边界带硬负样本 InfoNCE 与条件 HSIC 去相关分别从"区分紧邻外部"和"不追随通用边缘"两侧直接操作化 §1 与 RQ2；共形风险控制可给"缺失误报率"有限样本保证（评估工具，不是训练增益）。

### Cited Findings
- Chizat、Peyré、Schmitzer、Vialard 把熵正则推广到不平衡 OT，算法只需对耦合做对角缩放（逐点乘），是 Sinkhorn 的推广，可视为结构极简的 Dykstra 迭代；不平衡版本允许任意正测度间的松弛传输（Math. Comp. 2018, 87:2563–2609）— [V] [arXiv 1607.05816](https://arxiv.org/abs/1607.05816)；[AMS](https://www.ams.org/journals/mcom/2018-87-314/S0025-5718-2018-03303-8)
- "Unbalanced Optimal Transport: A Unified Framework for Object Detection" 把不平衡 OT 用于检测中的匹配 — [V 仅题目] [arXiv 2307.02402](https://arxiv.org/pdf/2307.02402)
- Contrastive Boundary Learning（CVPR 2022）通过跨边界对比点特征、利用多尺度场景上下文改进点云分割的边界表现，作者报告在 RandLA-Net 上 +3.3 mIoU — [V] [arXiv 2203.05272](https://arxiv.org/abs/2203.05272v1)；[CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Tang_Contrastive_Boundary_Learning_for_Point_Cloud_Segmentation_CVPR_2022_paper.html)
- IBA（Information Bottleneck Attribution, ICLR 2020 oral）向中间特征图注入噪声以限制信息流，以比特量化各区域提供的信息；作者称接近 0 的区域对决策不必要；代码在 BioroboticsLab — [V] [arXiv 2001.00396](https://arxiv.org/abs/2001.00396)
- 共形风险控制（CRC，Angelopoulos 等）对单调损失（如 FNR）的期望给出界，分割版本对逐像素概率取阈值；后续工作指出普通 CRC 可能让部分图像 FNR 很高而其他接近零，提出条件版本（CRA）与自适应版本（AA-CRC）— [V] [Conditional Conformal Risk Adaptation](https://arxiv.org/abs/2504.07611)；[AA-CRC, arXiv 2406.17819](https://www.arxiv.org/pdf/2406.17819v4)
- 用共形预测控制图像分割假阳性的工作 — [V 仅题目] [arXiv 2511.15406](https://arxiv.org/html/2511.15406v1)

### Inferences

#### O1. 不平衡 Sinkhorn 对齐：响应测度 ↔ 部件测度（缺失时自动惩罚误报）【推导严格；用于可解释滤波器为新】
- **定义**：α_p = Σ_x a_p(x)δ_x（不归一化），β_p = κ·Σ_x m̃_p(x)δ_x（缺失时 β_p=0）；
  UOT_ρ(α,β) = min_{π≥0} ⟨c,π⟩ + ε·KL(π|α⊗β) + ρ·KL(π1|α) + ρ·KL(πᵀ1|β)，KL 为广义 KL：KL(p|q)=Σ p log(p/q) − p + q。
- **缺失情形的推导**：β=0 ⇒ 第二边缘约束迫使 π=0 ⇒ 代价 = ρ·KL(0|α) = **ρ·Σ_x a_p(x)**，正是总误响应质量的 L1 惩罚。
- **存在情形**：(i) 即使预测与 GT 支撑不相交，W 型代价仍给出指向 GT 的梯度（BCE/IoU 只给局部梯度）；(ii) 用 TV 松弛（partial OT）时可精确地说：只有 c(x,y) < 2ρ 的质量会被传输，更远的质量被销毁/新建——ρ 就是"容忍的定位误差半径"，可按部件大小设定（RQ4）。KL 松弛下这一界是定性的。
- **边界测度版**：β_p^∂ = Σ_{x∈∂Ω} δ_x，α_p^∂ = |∇a_p| 的测度——比 Chamfer 距离更平滑的轮廓对齐。
- **代价**：HW=56×56=3136 点时，用可分离网格核（log 域）每次 Sinkhorn 迭代 O(HW·(H+W))，几十次迭代，可接受；或用 GeomLoss [M]。
- **最近先行工作**：Chizat 等 [V]；Wasserstein Dice（Fidon 等 2017）[M]；UOT 检测 [V 题目]。

#### I1. 边界带硬负样本 InfoNCE（部件–外环对比）【已有相近先行；用于部件滤波器与 R+E 对照为新】
- **损失**：对部件 p，锚点 u∈Ω_p 内部（去掉内侧 ε 带以避开标注噪声），正样本 = 同部件其他图像的内部像素，负样本 = 外环 Ring_p（宽 δ，同样留出 ε 间隙）+ 少量远背景：
  L = −log [exp(sim(u,u⁺)/τ) / (exp(sim(u,u⁺)/τ) + Σ_{v∈Ring} exp(sim(u,v)/τ))]。
- **性质**：InfoNCE 是互信息下界（Oord 2018 [M]）；把负样本集中到外环 ⇒ 梯度集中在"部件 vs 紧邻结构"的区分上，正是 §1 原文要回答的问题。间隙 ε 由 G3 的 σ_a 设定，避免把标注噪声当负样本。
- **R+E 对应版本**：负样本取"通用边缘两侧"的像素，像素预算匹配 ⇒ 天然构成 RQ2 的对照。
- **最近先行工作**：CBL [V]；像素级跨图对比（Wang 等 ICCV 2021）[M]。

#### I2. 条件 HSIC 去相关：部件滤波器在部件外不应追随通用边缘 【RQ2 定向；新组合】
- **损失/诊断**：令 U_p = {x: φ_p(x) > δ}（部件外、离开外环），E(x) 为 Canny/Sobel 边缘能量。L_HSIC = HSIC(a_p|_{U_p}, E|_{U_p})，HSIC = (n−1)^{-2} tr(K H L H)（高斯核，有偏估计）。
- **性质**：HSIC=0 ⟺ 独立（特征核时）；该项只惩罚部件**外部**与边缘的统计依赖，不限制部件轮廓处的响应（那里依赖是合理的）。
- **诊断版（零训练）**：对 R / R+B / R+E 三臂各算一次，预测（未运行）：R+E 的 HSIC 最高。它把"部件特定 vs 通用边缘"变成一个可报告的数。
- **最近先行工作**：Gretton 等 2005 HSIC [M]；HSIC bottleneck（Ma, Lewis, Kleijn AAAI 2020）[M]。

#### I3. 逐滤波器变分信息瓶颈 【已有先行；推测性训练用法】
- **形式**：Z_p = λ_p(x)·a_p(x) + (1−λ_p(x))·ε，ε~N(μ_bg, σ_bg²)（IBA 式 [V]）；最小化 −I(Z_p; y_p, m_p) 的变分下界 + β·Σ_x KL(q(Z_p(x)|x)‖r(Z_p(x)))。
- **鼓励**：滤波器只传递对部件存在/位置有用的信息；λ_p 图本身是"该滤波器真正使用的区域"，可与 GT 掩码比较作为诊断。
- **风险**：训练用法会改变模型容量（与匹配对照原则冲突），建议只做诊断。

#### I4. 共形风险控制的缺失误报保证 【评估工具；已有先行】
- **形式**：在 val（校准集）上选阈值 λ̂，使 (n/(n+1))·R̂_n(λ) + B/(n+1) ≤ α，R 为"缺失部件图像上任一像素超阈值"的单调损失；CRC 保证 E[R_test(λ̂)] ≤ α（可交换性下，有限样本）。
- **用途**：把 §4"误响应阈值只在验证集确定"做成带保证的规程；不同臂在**同一 α** 下比较其代价（定位召回、IoU）。注意 [V] 文献指出普通 CRC 的保证是边际的，按部件/大小分层需 Mondrian 版。
- **训练扩展（推测）**：conformal training（Stutz 等 ICLR 2022）[M]。

#### I5. 存在识别 = 互信息下界；LSE 池化温度的权衡 【推导简单】
- I(max_x a_p; y_p) ≥ H(y_p) − E[BCE]（Barber–Agakov），所以普通存在 BCE 已在优化 MI 下界。可调的是池化：LSE_τ 从均值（τ→∞）到最大值（τ→0）连续变化；τ 小 ⇒ 识别对单点误响应敏感但定位尖锐，τ 大 ⇒ 反之。建议把 τ 作为协议中**固定**的超参，并报告敏感度，以免 R/R+B 之间因池化不同产生差异。

---

## 问题五：因果/反事实家族，以及内部已有想法（1–5）的形式化与风险

### Takeaway
内部想法可以保留，但每个都需要"活动量匹配"或"形状匹配"的对照才能避免伪迹：遮挡沉默损失会教滤波器检测遮挡物边缘；滤波器抑制诊断需要匹配平均激活、空间频谱与边缘相关性的对照滤波器；ERF 泄漏惩罚用 Hutchinson 随机探针可把代价降到每步一次 JVP。

### Cited Findings
- IBA 声称信息论基础使归因有比特单位的绝对参照，并保证接近 0 的区域不被决策需要 — [V] [arXiv 2001.00396](https://arxiv.org/abs/2001.00396)
- PDiscoNet 用 part-dropout 防止单一部件主导分类 — [V] [arXiv 2309.03173](https://arxiv.org/abs/2309.03173)
- RIVAL10 为每个样本提供 18 个属性的完整二值标签（所有正例都标注，非部分标注），每个正属性实例都有分割掩码，并有整物体掩码；metallic、hairy、wet、tall、long、rectangular、patterned 等属性直接用整物体掩码作为属性分割 — [V] [RIVAL10 paper](https://arxiv.org/pdf/2201.10766)；[项目页](https://mmoayeri.github.io/RIVAL10/index.html)；[repo](https://github.com/mmoayeri/rival10)

### Inferences

#### C1. 反事实擦除损失（内部想法 2）+ 形状匹配的对照擦除 【已有相近先行；需对照】
- **形式**：x_{−p} = 擦除部件 p 的图像（模糊/均值/修补填充）；
  L_cf = Σ_p E[‖a_p(x_{−p})‖₁] + μ Σ_{q≠p} E[‖a_q(x_{−p}) − a_q(x)‖²]。
- **伪迹风险与修复**：硬遮挡会在 ∂Ω_p 处制造新边缘，滤波器可能学会"有遮挡边就沉默/点亮"。必须加**对照擦除** x_{−r}：r 为把 m_p 平移到物体内另一位置（同形状、同面积）的掩码，要求 a_p(x_{−r}) ≈ a_p(x)（若 r 不与 Ω_p 相交）。这样沉默只能由"部件内容消失"解释。
- **注意**：RIVAL10 只有 18 个属性且其中 7 个是整物体掩码 [V]，擦除整物体属性没有意义；C1 只对 11 个局部属性做。
- **最近先行工作**：Right for the Right Reasons（Ross 等 2017）[M]；CutMix/擦除增强 [M]；因果中介分析（Vig 等 NeurIPS 2020）[M]。

#### C2. 活动量 + 频谱 + 边缘相关性三重匹配的滤波器抑制诊断（RQ5）【诊断设计；新】
- **问题**：§1 要求抑制"similarly active control filters"。只匹配平均激活不够：部件滤波器通常是空间稀疏、低频的，而随机对照可能是高频纹理滤波器，二者对分类的影响差异可能来自频谱而非语义。
- **匹配规则**：对每个部件滤波器 f_p，在同层选对照 f_c 使 (i) 平均激活 E[a]、(ii) 激活空间稀疏度（如 L1/L2 比）、(iii) 径向功率谱质心、(iv) 与边缘能量的相关性（I2 诊断）都在容差内（倾向得分或马氏距离最近邻）。报告 Δacc(f_p) − Δacc(f_c) 的配对 bootstrap CI。
- **干预方式**：零替换 vs 均值替换 vs 重采样替换（从其他图像同滤波器取值）都报告；后者分布外程度最低（causal scrubbing 一类工作的建议 [M]）。

#### C3. ERF 泄漏惩罚（内部想法 3）的可算版本 【推测性训练用法；代价分析严格】
- **形式**：L_ERF = Σ_p E_x Σ_{u∈Ω_p} ‖∂a_p(u)/∂x ⊙ (1 − dil(m_p))‖²，即部件滤波器在部件内的输出对部件外（膨胀后）输入像素的敏感度。
- **估计**：Hutchinson：对随机 Rademacher 探针 v，E‖Jᵀv‖² 用一次 VJP（反向）得到 ⇒ 每步额外约 1 次反传。
- **风险**：会限制上下文使用，可能损害识别（部件识别本身需要上下文），与 RQ5 冲突；建议只在外环之外（远场）惩罚，并作为"代价/收益"的一个可调轴报告。

#### C4. 可见性门控对数几率组合（内部想法 4）与 CMF-Part（内部想法 5）
- **门控组合**：logit_c = b_c + Σ_p w_{cp}·g_p·s_p，g_p = σ(LSE(s_p) − b_p)（与 A1 的汇点质量是同一个量），s_p 为部件证据；等价于"缺失时该部件证据不进入分类"。性质：抑制部件 p 的效应 = w_{cp}g_ps_p，可解析分解，直接服务 RQ5。最近先行：Concept Bottleneck Models（Koh 等 ICML 2020）[M]。
- **CMF-Part（条件匹配滤波）**：滤波器 w_p(·|context) 由类别或全局上下文调制（FiLM 式）。风险：条件化让滤波器语义随类别漂移，降低"单滤波器 = 单部件"的可解释性；建议仅作备选。

#### M1. RQ3 的直接可测量：区域与边界梯度的余弦 【诊断；新用法】
- 每 k 步记录 cos(∇_θL_R, ∇_θL_B)（仅部件头参数与共享骨干分开记录）。负值 = 冲突，接近 1 = 冗余（G2 预言方向化边界项会接近冗余），中间值 = 互补。代价一次额外反传。最近先行：PCGrad（Yu 等 NeurIPS 2020）的梯度冲突度量 [M]。

---

## 问题六：从噪声边界稳健学习、部件大小、基础模型先验

### Takeaway
STEAL 一类"训练中主动对齐噪声边界"的方法可直接借来回答 RQ4 的边界质量问题，但要注意它会改变监督内容本身；基础模型（DINOv3/SAM）最适合作为**边界质量估计器**或独立的附加臂，不应混入 R+B，否则无法区分"边界"与"更强特征先验"的贡献。

### Cited Findings
- STEAL（"Devil is in the Edges", CVPR 2019）加入边界细化层与损失使语义边缘细而准，并在训练中把噪声人工标注边缘对齐到真实边界（active alignment）— [V] [arXiv 1904.07934](https://arxiv.org/abs/1904.07934)；[项目页](https://research.nvidia.com/labs/toronto-ai/STEAL)
- DINOv3（arXiv 2508.10104，2025-08）引入 Gram anchoring 以解决长训练中稠密特征图退化；称在稠密基准上显著超过包括利用掩码先验的 AM-RADIO 在内的模型 — [V] [arXiv 2508.10104](https://arxiv.org/abs/2508.10104)；[Meta 页面](https://ai.meta.com/research/publications/dinov3/)
- Amir 等发现自监督 DINO-ViT 特征以细空间粒度编码良好定位的语义信息（如物体部件），仅用 k-means 等零样本方法即达到部件共分割 SOTA，部件共分割时只在前景描述子上聚类 — [V] [arXiv 2112.05814](https://arxiv.org/abs/2112.05814)

### Inferences

#### R1. 主动边界对齐（STEAL 式）+ 标注质量加权 【已有先行；用于 RQ4】
- **形式**：交替优化：(a) 固定网络，对每个部件边界做受限的水平集演化 φ ← φ − η(κ + g(∇a_p)) 使标注边界向响应梯度极大处移动，位移限制在 |Δ| ≤ σ_a；(b) 固定边界，训练网络。质量权重 q_p = exp(−|Δ|²/2σ_a²)。
- **对研究的含义**：对齐后的边界本身就是"质量"指标（位移量）——可以按 q_p 分箱回答"增益是否依赖边界质量"。但对齐后的 R+B 臂已不是"从掩码提取的边界"，需作为独立臂（R+B_aligned）登记。
- **最近先行工作**：STEAL [V]；SEAL（Yu 等 ECCV 2018）[M]。

#### R2. 按部件大小的课程与归一化 【简单】
- 结合 G1：小部件边界项相对权重 ∝ 1/r。建议协议**固定**一种归一化（例如每部件损失除以 P_p 或 A_p），并把"不归一化"作为敏感性分析，而不是看结果后再选。课程（先大后小）只作为可选附加，不进入主比较。

#### F1. 基础模型先验：只做质量估计器或独立臂 【设计建议】
- **用法 1（推荐）**：用 DINOv3 [V] 特征或 SAM 对 RIVAL10 部件掩码边界打分（掩码边界两侧特征差异 / SAM 精修后的位移），得到逐实例边界质量，用于 RQ4 的分箱——不进入训练。
- **用法 2（独立臂）**：蒸馏 DINO 特征到部件滤波器（L = ‖P a_p − DINO 部件簇响应‖²）。这引入了远强于"边界"的外部信息，若与 R+B 混合，将无法回答 RQ1/RQ2。
- **伪边界**：Amir 等 [V] 的前景内聚类可生成伪部件边界，可作为"R+伪边界"的额外对照，检验"部件特定性"是否需要人工标注。

#### T1. 拓扑先验（连通分量数）【[推测]，低优先】
- wheels（多个）、ears（通常 2 个）等部件有可预期的分量数；可用持久同调损失（Hu 等 NeurIPS 2019）[M] 或 soft-clDice [V] 约束。RIVAL10 是否标注为分离实例未核实，优先级低。

#### 优先级建议（全部未运行；按"对 RQ 的诊断力 / 成本 / 风险"排序）
1. **零训练诊断先行**（可在现有 R 基线上马上做）：S1 的 d′_ring vs d′_bg、I2 的 HSIC、S4 的边界局部相位、S5 的 R²_edge、M1 的梯度余弦、G6 的远场误响应质量。它们把 RQ1/RQ2/RQ3 变成可报告的机制量。
2. **协议层修正**：G1 的 R-rw 重加权对照臂；G5 的"边界损失必须作用在部件滤波器自身"；A5 的分辨率条件；G3 的带宽 = 标注噪声。
3. **候选新方法（单独登记为新臂，不替换主比较）**：A1（汇点注意力，统一定位/识别/缺失）、O1（不平衡 OT）、S1 训练版、I1 外环 InfoNCE、S2 软约束 LCMV。
4. **高风险/推测**：S4 训练版、A3、I3 训练版、C3、T1、CMF-Part。

### Gaps
- 以下引用本会话**未核实**（凭记忆），使用前须用 `lit-review` 核对作者、年份、出处：Pérez 等 2003 Poisson image editing；Xue 等 AAAI 2020 SDF 回归；Carlson 1988 对角加载；Li–Stoica–Wang 2003 鲁棒 Capon；Amos & Kolter 2017 OptNet；Freeman & Adelson 1991；Worrall 等 2017 Harmonic Networks；Weiler & Cesa 2019 E(2)-CNN；Canny 1986；Kovesi 1999 phase congruency；Felsberg & Sommer 2001 monogenic signal；Oyallon 等 2017 hybrid scattering；DETR（Carion 2020）；Darcet 等 2024 ViT registers；Xiao 等 2023 attention sinks；SCOPS（Hung 2019）；ProtoPNet（Chen 2019）；Cootes 1995 ASM；Deep Snake（Peng 2020）；FPN、HRNet、deformable conv；Fidon 2017 Wasserstein Dice；GeomLoss；Oord 2018 CPC/InfoNCE；Wang 等 2021 像素对比；Gretton 2005 HSIC；Ma–Lewis–Kleijn 2020 HSIC bottleneck；Stutz 等 2022 conformal training；Ross 等 2017 RRR；Vig 等 2020 因果中介；causal scrubbing；Koh 等 2020 CBM；Yu 等 2020 PCGrad；SEAL（Yu 2018）；Hu 等 2019 TopoLoss；Zhang 等 2018 ICNN 的具体损失形式。
- 我**没有找到**（检索次数有限，约 19 次）以下组合的先行工作，因此不能断言新颖，只能说"本次检索未见"：用部件外环做匹配滤波噪声协方差（S1）；把 R vs R+B 的差异写成 Sobolev 重加权并据此设对照臂（G1）；用单演相位区分区域型/边缘型滤波器（S4）；带汇点的部件注意力用于可解释滤波器（A1）；不平衡 OT 用于部件缺失误报（O1）；条件 HSIC 针对通用边缘（I2）。新颖性判断前须做针对性检索。
- RIVAL10 的具体属性列表、局部属性是否按实例分开、掩码分辨率与边界质量本次未逐一核实（只核实了"18 属性 + 每个正例掩码 + 7 个整物体属性"）。
- "existing concept-filter model"（锚点 §5 Q1）未确认，因此上述机制是"附加在哪个基座上"、区域损失的原始形式未定；S2/C4 等与基座读出方式强相关。
- 所有"预测"均未运行，无任何 dev/confirm 级证据；部分推导（G3 正态位移模型、A5 采样条件、O1 的 TV 截断半径）依赖局部直边界、低曲率等近似条件，小而弯曲的部件上需数值验证。
