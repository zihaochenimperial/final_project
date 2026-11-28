# 边界 / 边缘 / 轮廓监督技术及其数学：作为"部件滤波器响应跟随部件几何"的训练构件

> 服务对象：RESEARCH_ANCHOR §2 的 RQ1–RQ4（主要是 RQ1/RQ2/RQ3/RQ4 的损失设计、对照设计与分层分析）。
> 证据级别：本文件全部为**文献调研**，不含本项目任何实验结果。
>
> **核实方式与可信度说明（重要）**：
> - 本会话网络环境中 `arxiv.org` 与 `openaccess.thecvf.com` **无法直接抓取**（DNS 不可达）。核实只能通过 WebSearch 的检索摘要（摘要由检索工具生成，属"二手级"）与 GitHub README（`LIVIAETS/boundary-loss` 已直接读取）。
> - 标注 **[检索核实]**：论文存在、作者/会议、核心思想、数字已在检索结果中出现。
> - 标注 **[记忆·未核实]**：公式或细节来自模型已有知识，**未对照原文 PDF 逐式核对**。引用前必须回原文核对（建议用 `lit-review` 技能，并把 arxiv.org 加入网络白名单）。
> - 所有公式按统一记号重写：$\Omega$ 为像素域，$m\in\{0,1\}^\Omega$ 为部件区域掩码，$\partial m$ 为其轮廓，$r$ 为某滤波器响应图（如 14×14），$\hat r=\sigma(a r+b)$ 为其概率化版本，$\uparrow$ 表示上采样到掩码分辨率。

---

## Q1. 边缘检测学习：HED、RCF、BDCN、PiDiNet、EDTER、DiffusionEdge、UAED，以及边缘标签噪声（多标注者、"crisp edge" 损失）

### Takeaway
边缘检测学习的核心工具只有三类：**(i) 类别平衡加权 BCE**（HED 起，处理边缘像素极少）；**(ii) 深度监督/多尺度侧输出 + 融合**（HED/RCF/BDCN）；**(iii) 面向标注歧义与"粗边"的损失**（RCF 的多标注者共识与忽略区、Deng 2018 的 Dice 类损失、UAED 的不确定性加权）。对本项目来说，最能直接搬到"滤波器响应图"上的是 (i) 和 (iii)。(ii) 中的"侧输出深度监督"可以对应到"在多个层级的部件滤波器上同时施加监督"。PiDiNet 的"像素差分卷积"把边缘检测与**导数滤波器**显式联系起来，是连接匹配滤波理论（锚点文献 [2]）的好桥梁。

### Cited Findings
- **HED（Xie & Tu, ICCV 2015）**是锚点文献 [5]。在 PiDiNet 论文的 BSDS500 对比表中，HED 的 ODS = 0.788，RCF 0.806，BDCN 0.820，PiDiNet 0.807，PiDiNet-tiny 0.787 [检索核实] — [PiDiNet repo](https://github.com/hellozhuo/pidinet)；[PiDiNet arXiv 2108.07009](https://arxiv.org/abs/2108.07009)。注：HED 原 ICCV 版报告值可能与 0.788 不同（不同训练设置），[记忆·未核实]，需核对原文。
- **HED 损失 [记忆·未核实，需核原文 §2.2]** — [HED CVF 页面](https://openaccess.thecvf.com/content_iccv_2015/html/Xie_Holistically-Nested_Edge_Detection_ICCV_2015_paper.html)：
  - 第 $m$ 个侧输出的类别平衡 BCE：
    $\ell^{(m)}_{side} = -\beta\sum_{j\in Y_+}\log\Pr(y_j{=}1\mid X;W,w^{(m)}) - (1-\beta)\sum_{j\in Y_-}\log\Pr(y_j{=}0\mid X;W,w^{(m)})$，其中 $\beta = |Y_-|/|Y|$，$1-\beta=|Y_+|/|Y|$。
  - 融合层：$\hat Y_{fuse}=\sigma\big(\sum_{m=1}^{M} h_m A^{(m)}_{side}\big)$，$h_m$ 为可学融合权重。$\mathcal L_{fuse}$ 为 $\hat Y_{fuse}$ 与 $Y$ 的交叉熵。
  - 总目标：$\mathcal L = \sum_m \alpha_m \ell^{(m)}_{side} + \mathcal L_{fuse}$（深度监督）。
  - 官方代码（Caffe）：`github.com/s9xie/hed` [记忆·未核实]。
- **RCF（Liu et al., CVPR 2017 / TPAMI）[记忆·未核实]**：每个 stage 使用**所有**卷积层的特征（不只最后一层）。损失针对多标注者：把多个标注者的二值边缘平均成概率 $y\in[0,1]$；$y=0$ 为负样本；$y\ge\eta$ 为正样本；$0<y<\eta$ 的像素**被忽略**（视为有争议）。权重为 $\alpha=\lambda\,|Y_+|/(|Y_+|+|Y_-|)$（负样本）和 $\beta=|Y_-|/(|Y_+|+|Y_-|)$（正样本）。官方代码 `github.com/yun-liu/RCF` [记忆·未核实]。ODS 0.806 的数字见上方 PiDiNet 表 [检索核实]。
- **BDCN（He et al., CVPR 2019）[记忆·未核实]**：双向级联，每层只用"该尺度应负责的"边缘监督，即 layer-specific supervision：用 GT 减去其他方向已预测部分得到本尺度目标。另用 Scale Enhancement Module（多膨胀率卷积）。ODS 0.820 [检索核实，PiDiNet 表]。
- **PiDiNet（Su et al., ICCV 2021）**：提出 pixel difference convolution（PDC），"先计算图像中的像素差，再与卷积核权重相乘求和"。小于 0.1M 参数的版本可达 200 FPS，性能相当；主模型在 BSDS500 上 ODS 0.807，高于记录的人类水平 0.803 [检索核实] — [PiDiNet repo](https://github.com/hellozhuo/pidinet)。TPAMI 2024 扩展版加入 Binary PDC，并把该网络用于识别任务 [检索核实]。
  - PDC 数学 [记忆·未核实]：$y=\sum_{i}w_i\,(x_i - x'_i)$，其中 $(x_i,x'_i)$ 为中心/角向/径向像素对。推理时可以等价地重参数化为普通卷积（权重做线性变换），所以 PDC 本质上是**受约束为零均值/差分型的卷积核**，即导数滤波器族。
- **EDTER（Pu et al., CVPR 2022）**：两阶段 Transformer，先在粗 patch 上做全局编码，再在细 patch 上做局部编码，得到清晰锐利的边界。代码：[github.com/MengyangPu/EDTER](https://github.com/mengyangpu/edter) [检索核实] — [CVF 页面](https://openaccess.thecvf.com/content/CVPR2022/html/Pu_EDTER_Edge_Detection_With_Transformer_CVPR_2022_paper.html)。
- **DiffusionEdge（Ye et al., AAAI 2024）**：自称第一个用于通用边缘检测的扩散模型。代码：[github.com/GuHuangAI/DiffusionEdge](https://github.com/GuHuangAI/DiffusionEdge) [检索核实] — [arXiv 2401.02032](https://arxiv.org/abs/2401.02032)。在潜空间扩散并使用"不确定性蒸馏"损失，直接输出 crisp 边缘、无需后处理 [记忆·未核实]。
- **UAED（Zhou et al., CVPR 2023，"The Treasure Beneath Multiple Annotations"）**：指出现有方法用简单投票融合多标注、忽略边缘固有歧义与标注者偏差。UAED 把确定性标签空间转为**可学习的高斯分布**，方差度量标注之间的歧义程度，再用自适应加权损失**强调高不确定性像素**。在 BSDS 与 Multicue 上评测；代码 [github.com/ZhouCX117/UAED](https://github.com/ZhouCX117/UAED) [检索核实] — [CVF 页面](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_The_Treasure_Beneath_Multiple_Annotations_An_Uncertainty-Aware_Edge_Detector_CVPR_2023_paper.html)。RankED（arXiv 2403.01795）的表中 UAED 为 ODS .895 / AP .949，EDTER 为 .894 / .944（多标注设定下）[检索核实] — [RankED](https://arxiv.org/pdf/2403.01795)。
  - UAED 损失形式 [记忆·未核实]：网络输出逐像素 $\mu,\sigma$，重参数化采样 $z=\mu+\sigma\epsilon$，$\hat y=\mathrm{sigmoid}(z)$；对随机抽取的某一标注者标签做加权 BCE；不确定性 $\sigma$ 经单调函数变成像素权重。
- **Deng et al., "Learning to Predict Crisp Boundaries"（ECCV 2018）**：指出基于 CNN 的边缘检测普遍输出**粗边**，需要 NMS 等后处理。论文提出一种对不平衡数据非常有效、能让 CNN 直接输出 crisp 边界的新损失；网络为自底向上/自顶向下结构；BSDS500 ODS .815，NYUD .762 [检索核实] — [ECCV 2018 CVF 页面](https://openaccess.thecvf.com/content_ECCV_2018/html/Ruoxi_Deng_Learning_to_Predict_ECCV_2018_paper.html)。
  - 损失公式 [记忆·未核实]：Dice 类相似度损失 $\mathcal L_D(P,G)=\dfrac{\sum_i p_i^2+\sum_i g_i^2}{2\sum_i p_i g_i}$，与类别平衡 BCE 组合为 $\mathcal L=\alpha\,\mathcal L_D+\beta\,\mathcal L_{BCE}$。检索摘要只说该损失"基于图像相似度"，**未明确说是 Dice**，须核原文 §3。
- HED/RCF 以来的边缘网络多沿用加权 BCE；InverseForm 论文认为加权 CE 不适合度量"边界的偏移"[检索核实] — [InverseForm CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Borse_InverseForm_A_Loss_Function_for_Structured_Boundary-Aware_Segmentation_CVPR_2021_paper.pdf)。

### Inferences
- **把 HED 式加权 BCE 搬到滤波器响应上**：设部件 $k$ 的滤波器响应为 $r_k$。边界臂 (b) 的最简实现是：先把 $r_k$ 上采样（$r_k\!\uparrow$），再取 $\hat b_k=\sigma(a\,|\nabla(r_k\!\uparrow)|+c)$ 或 $\hat b_k=\sigma(a\,r_k\!\uparrow+c)$，然后对边界目标 $b_k=\mathrm{band}_w(\partial m_k)$ 做 $\beta$ 加权 BCE。要先决定"**响应的梯度跟随边界**"还是"**响应本身在边界处高**"：前者让滤波器仍是区域检测器但边缘锐利，后者让滤波器变成轮廓检测器。两者语义不同，必须在协议中冻结（见 Q6）。
- **深度监督的对应物**：HED 的侧输出对应"在 layer3（28×28）与 layer4（14×14）上各放一组部件滤波器并分别监督"。这能直接回应 RQ4 中"小部件在 14×14 消失"的问题，但会改变模型容量，所以三个臂必须同时使用同样的多层结构才算匹配对照（AGENTS.md §1）。
- **"crisp"损失的意义**：薄边界目标下的 BCE 使响应"变胖"，这会让边界监督退化为"围绕轮廓的带状区域监督"。Dice 类损失对整体重叠敏感、对像素计数不敏感，可降低这种退化。但 14×14 网格上 1 个 cell = 16 px，crisp 在特征图分辨率上本就不可能，只能在上采样后的图上讨论。
- **PiDiNet 与匹配滤波**：PDC 证明"把卷积核限制为差分（导数）形式"在边缘任务上几乎不损失精度。由此可做一个机制诊断：经边界监督后，部件滤波器（或其输入层）的核是否更接近零均值/导数型？例如测核的 DC 分量占比、或其频谱的高频能量比。这可以作为 RQ1/RQ3 的可解释性证据。
- **UAED/RCF 的多标注思路在 RIVAL10 上的替代**：RIVAL10 每图一份掩码，没有多标注者。可以用**掩码扰动**（形态学开/闭、轮廓随机位移、不同下采样方式）构造"伪多标注"，再像 RCF 那样忽略不一致像素，或像 UAED 那样以方差加权。这同时为 RQ4 的"边界质量"维度提供可控变量。
- **EDTER/DiffusionEdge 太重，不适合作为被训练模型**，但可作为对照臂 (c)"通用图像边缘目标"的**离线生成器**。注意：BSDS 训练的检测器会学到物体边界，可能包含部分部件边界，从而**削弱 (b) 与 (c) 的区分度**。所以 (c) 的首选是"无语义"的 Sobel/Canny（或 PiDiNet 作为第二种 (c)），并把这一点写进协议。

### Gaps
- HED 原文 ICCV 版的 ODS、$\alpha_m$ 取值，RCF 的 $\eta,\lambda$ 默认值，BDCN 的精确监督分解式：均未能直接读取原文核实（arxiv/CVF 不可达）。
- Deng 2018 损失是否就是上述 Dice 形式、与 BCE 的权重：未核实。
- UAED 中不确定性到权重的确切函数：未核实。
- 没有找到"把边缘检测损失用于单个滤波器响应（而非检测头）"的直接先例。

---

## Q2. 语义/类别感知边界：CASENet、SEAL、STEAL、DFF、Gated-SCNN、InverseForm、SegFix、BPR、Boundary IoU

### Takeaway
语义边界线的关键进展是**把"标注边界不准"当成显式变量**：SEAL 用二分图最小代价指派对齐潜在真边界，STEAL 用"沿法向的 NMS 损失 + 水平集主动对齐"。分割线的关键进展是**用边界任务正则化区域任务**：Gated-SCNN 的 shape stream 与双任务损失、InverseForm 的变换距离损失。对 RIVAL10 粗掩码，STEAL 的 NMS 损失（只要求响应在法向上取峰、不要求精确位置）和 SEAL 式"容许位移"的对齐思想，比普通 BCE 更契合"边界质量差"的现实。

### Cited Findings
- **CASENet（Yu et al., CVPR 2017）**：把类别感知语义边缘检测表述为**多标签**问题，一个像素可属于多个类别；对 $K$ 个类别输出 $K$ 张边缘图 [检索核实] — [CVF 页面](https://openaccess.thecvf.com/content_cvpr_2017/html/Yu_CASENet_Deep_Category-Aware_CVPR_2017_paper.html)；[MERL 代码许可页](https://merl.com/research/license/CASENet)。主干为带膨胀卷积的修改版 ResNet-101 [检索核实，SEAL repo 说明]。
  - 多标签损失 [记忆·未核实]：$\mathcal L=\sum_k\sum_p\big[-\beta\,Y_k(p)\log\hat Y_k(p)-(1-\beta)(1-Y_k(p))\log(1-\hat Y_k(p))\big]$，$\beta$ 为非边缘像素比例；底层特征与每类顶层激活做"共享拼接"（shared concatenation）融合。
- **SEAL（Yu et al., ECCV 2018）**：FCN 式边缘学习因边缘结构精细，容易受错位标签影响，众包标签更严重。SEAL 把真边缘位置当作潜变量与网络联合学习；潜标签的优化可转化为**二分图最小代价指派**问题。在该框架下，普通 sigmoid CE 反而表现好，作者归因于对齐减少了正样本的混淆。SEAL 达到 SOTA，并能自动精修噪声标注 [检索核实] — [NVIDIA 页面](https://research.nvidia.com/publication/2018-09_simultaneous-edge-alignment-and-learning)；[arXiv 1808.01992](https://arxiv.org/abs/1808.01992)；代码 [github.com/Chrisding/seal](https://github.com/Chrisding/seal)。
  - 数学骨架 [记忆·未核实]：$\min_{W,\hat Y}\ -\log P(\hat Y\mid X;W)$，约束为 $\hat Y$ 由噪声标签 $Y$ 在邻域内一一移位得到。E 步：给定 $W$，在"标注边缘像素—候选像素"二分图上解最小代价指派（代价 = 负对数似然 + 位移惩罚）。M 步：给定 $\hat Y$ 更新 $W$。交替进行。
- **STEAL（Acuna, Kar, Fidler, CVPR 2019，"Devil is in the Edges"）**：提出可插到任何边界检测器上的边界细化层与损失，在训练中**显式推理标注噪声**。训练直接优化 NMS（而非把 NMS 当后处理），损失还正则化边缘方向，迫使检测器沿边缘**法向**取最大响应。训练中用主动对齐方案、以模型预测迭代精修 GT，NMS 与法向损失只施加在（精修后的）GT 边界位置 [检索核实] — [CVPR 2019 PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Acuna_Devil_Is_in_the_Edges_Learning_Semantic_Boundaries_From_Noisy_CVPR_2019_paper.pdf)；[项目页](https://research.nvidia.com/labs/toronto-ai/STEAL)；代码 [github.com/nv-tlabs/STEAL](https://github.com/nv-tlabs/STEAL)（检索描述为官方**推理**代码）。
  - 数字（**二手**，来自第三方评述，需核原表）：STEAL（NMS 损失 + 主动对齐）在 SBD 上 mean MF(ODS) 68.15%、AP 62.57%，CASENet 为 63.52%；仅 NMS 损失就带来明显提升；用于精修粗 Cityscapes 标注时，部分类别提升 >1.2% — [liner 评述](https://liner.com/review/devil-is-in-edges-learning-semantic-boundaries-from-noisy-annotations)。
  - NMS 损失 [记忆·未核实]：对 GT 边界像素 $p$ 及其法向 $\vec n_p$，沿法向取 $2L+1$ 个采样点，$h_k(p)=\dfrac{\exp(y_k(p)/\tau)}{\sum_{t=-L}^{L}\exp(y_k(p+t\vec n_p)/\tau)}$，$\mathcal L_{NMS}=-\sum_k\sum_p\log h_k(p)$。方向损失 $\mathcal L_{dir}=\sum_k\sum_p\|\cos^{-1}\langle \vec d_k(p),\vec n_p\rangle\|$，其中 $\vec d_k$ 由预测边界图的导数估计。主动对齐用测地主动轮廓式水平集演化 $\partial_t\phi = g\,(\kappa+c)\,|\nabla\phi|+\nabla g\cdot\nabla\phi$，$g=1/(1+f)$，$f$ 为预测边界强度。
- **DFF（Hu et al., AAAI 2019，Dynamic Feature Fusion）**：在 CASENet 基础上把固定融合权重改为**位置自适应**的融合权重 [记忆·未核实；本次检索未覆盖]。
- **Gated-SCNN（Takikawa et al., ICCV 2019）**：在常规分割 CNN 旁并行一条 shape stream；用常规流的高层激活**门控** shape stream 的低层激活以去除噪声；两流到顶层才融合。双任务损失鼓励预测分割与 GT 语义边界对齐；BCE 边界损失与 CE 分割损失相加，另有正则项。在 Cityscapes 上 mIoU 与边界 F-score 分别比强基线高约 2% 与 4%；对细小物体（电线杆、交通灯、交通标志）提升最多，**IoU 最多 +7%** [检索核实] — [ICCV 2019 PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf)；[项目页](https://research.nvidia.com/labs/toronto-ai/GSCNN)。注意：检索摘要指出，小物体增益来自"架构 + 损失"整体，**没有单独隔离双任务损失的消融**。
  - 公式 [记忆·未核实]：门控 $\alpha_t=\sigma(C_{1\times1}(s_t\,\|\,r_t))$，$\hat s_t=((s_t\odot\alpha_t)+s_t)^\top w_t$。总损失 $\mathcal L=\lambda_1\mathcal L_{BCE}(s,\hat s)+\lambda_2\mathcal L_{CE}(\hat y,f)$。双任务正则：$\zeta=\tfrac{1}{\sqrt2}\|\nabla(G*\arg\max_k p(y^k\mid r,s))\|$（用 Gumbel-softmax 使 argmax 可微），$\mathcal L_{reg\to}=\lambda_3\sum_{p\in\partial}|\zeta(p)-\hat\zeta(p)|$，$\mathcal L_{reg\leftarrow}=\lambda_4\sum_k\sum_p\mathbb 1_{s_p>thr}\,[\hat y^k_p\log p(y^k_p\mid r,s)]$。代码 `github.com/nv-tlabs/GSCNN` [记忆·未核实]。
- **InverseForm（Borse et al., CVPR 2021）**：用一个逆变换网络学习预测边界与目标边界之间的**参数化变换程度**，作为附加在 CE 上的插件项，推理时不增加模型大小与计算。作者认为加权 CE 不适合度量边界偏移；与 SegFix、Gated-SCNN 在 Cityscapes 上比较，并在 NYU-Depth-v2、PASCAL 上测试。训练流程：先训练逆变换网络，冻结后用其输出距离作为分割模型的损失，与 CE、边界损失组合 [检索核实] — [CVPR 2021 PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Borse_InverseForm_A_Loss_Function_for_Structured_Boundary-Aware_Segmentation_CVPR_2021_paper.pdf)；[损失综述 arXiv 2312.05391](https://arxiv.org/pdf/2312.05391)。
  - 公式 [记忆·未核实]：$\mathcal L_{IF}=\|\hat\theta(b_{pred},b_{gt})-I\|_F$（$\hat\theta$ 为预测的仿射/单应矩阵），$\mathcal L=\mathcal L_{CE}+\beta\,\mathcal L_{BCE}^{bdry}+\gamma\,\mathcal L_{IF}$。
- **SegFix（Yuan et al., ECCV 2020）、BPR（Tang et al., CVPR 2021, Boundary Patch Refinement）**：[记忆·未核实，本次检索未覆盖] SegFix 预测边界图与方向（偏移）场，把边界像素的标签替换为沿偏移方向的内部像素标签，是模型无关的后处理。BPR 沿预测边界裁剪小 patch，在高分辨率上细化。二者都是**后处理/细化**模块，不是可直接施加在滤波器上的损失。
- **Boundary IoU（Cheng et al., CVPR 2021）**：只在距 GT 或预测轮廓一定距离 $d$ 内的掩码像素上计算 IoU。Mask IoU 中内部像素数随尺寸平方增长、边界像素数线性增长，所以 Mask IoU 对大物体的边界误差不敏感；Boundary IoU 对大物体边界误差显著更敏感。对小物体，取决于 $d$，Boundary IoU 接近甚至等于 Mask IoU，从而不会过度惩罚小物体。$d$ 足够大时等价于 Mask IoU；$d$ 太小则严重惩罚微小错位，忽略轮廓本身的歧义 [检索核实] — [CVPR 2021 PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)。Metrics Reloaded 也引用该论证（边界像素线性、总像素平方增长）[检索核实] — [Metrics Reloaded arXiv 2206.01653](https://arxiv.org/pdf/2206.01653)。
  - 定义 [记忆·未核实]：$\mathrm{BIoU}(G,P)=\dfrac{|(G_d\cap G)\cap(P_d\cap P)|}{|(G_d\cap G)\cup(P_d\cap P)|}$，$G_d$ 为距 $G$ 轮廓 $\le d$ 的像素集合；COCO 设定中 $d$ 取图像对角线的 2%。API 代码 `github.com/bowenc0221/boundary-iou-api`（未核实）。

### Inferences
- **最可迁移的两个构件**：
  1. **STEAL 的 NMS 损失**只约束"沿法向的响应峰位于 GT 边界附近"，对整体平移和粗细的要求比 BCE 弱，天然适合粗掩码。在 14×14 响应上，必须先上采样到 56/112，再沿 GT 法向采样（$L$ 取若干像素），否则法向上只有 1–2 个 cell，没有"峰"可言。
  2. **SEAL 式对齐**：在一个容差邻域 $\mathcal N_\delta$ 内，让边界目标"吸附"到当前响应的最大梯度位置。给定 $r$，在 $\partial m$ 的每点沿法向 $\pm\delta$ 内取 $\arg\max|\nabla r\!\uparrow|$ 作为对齐后的目标，即"SEAL 的贪心/局部版"。风险是自我确认偏差，需要把 $\delta$ 冻结在 val 上决定（AGENTS.md §1）。
- **Gated-SCNN 的双任务正则**正是"区域预测的梯度应与边界一致"，即 $\|\nabla\hat m\|\approx\partial m$。这与本项目 (b) 臂"响应梯度跟随部件轮廓"在数学上同构，是最直接的先例；区别在于它监督分割头，而我们监督单个滤波器图。
- **Gated-SCNN 的 +7%（细小物体）是"架构 + 损失"的合并效果**，不能用来预测"仅加边界损失"的小部件增益。
- **Boundary IoU 应作为部件定位的次要指标**，与 Mask IoU 同报。对小部件，$d$ 必须以**输入像素**为单位固定（例如 $d$ = 一个特征 cell 的半宽 = 8 px @ stride 16），并在 val 上冻结。
- SegFix/BPR/InverseForm 依赖专门的头或额外网络，会破坏"同一容量"约束，只适合作为相关工作，不宜作为实验臂。

### Gaps
- DFF、SegFix、BPR 的具体公式与数字：本次未能检索核实。
- STEAL 的 68.15 / 63.52 来自二手评述，须核原文表格。
- InverseForm 的官方代码 URL（推测为 Qualcomm-AI-research/InverseForm）未核实。
- 没有找到在"部件级"（part-level）标注上做语义边界学习的直接研究。PASCAL-Part 上的部件边界学习文献本次未检索。

---

## Q3. 基于距离/几何的损失：Boundary loss、Hausdorff 损失、主动轮廓/水平集损失、SDF 回归、clDice/拓扑、Lovász、Chamfer、最优传输

### Takeaway
距离类损失的共同点是：**惩罚随误差离 GT 轮廓的距离增长**，所以对小幅错位天然宽容、对远处假响应严厉惩罚，这正是"粗/噪声掩码 + 部件缺失时的误响应"所需的性质。其中 **Kervadec Boundary loss** 形式最简单（$\int\phi_G\,s_\theta$，线性于响应、只需预计算距离图），最适合直接施加在上采样的滤波器响应上。代价是：必须与区域损失合用，否则会塌缩到空预测；且在部件缺失（$m\equiv0$）时距离图无定义，需要单独约定。

### Cited Findings
- **Boundary loss（Kervadec et al., MIDL 2019；扩展版 MedIA 2021, vol. 67）**：针对高度不平衡分割，区域求和在各类间相差数个数量级，影响训练表现与稳定性。作者把形状空间上的非对称 $L_2$ 距离写成**区域积分**，避免对轮廓点做局部微分计算；损失使用预计算的 GT 边界水平集（距离）函数加权 softmax 输出。该损失必须与区域损失合用；在 ISLES、WMH 上与 GDL 组合，提升性能并改善训练稳定性。代码 [github.com/LIVIAETS/boundary-loss](https://github.com/LIVIAETS/boundary-loss) [检索核实] — [PMLR v102](https://proceedings.mlr.press/v102/kervadec19a.html)。
- 官方 README（**直接读取**）：损失为"网络预测（softmax）与预计算距离图的逐像素乘积"。距离图在 dataloader 中用 `one_hot2dist` / `dist_map_transform` 计算，支持体素间距；距离图有符号（内部为负），因此损失可为负，这不影响最小化。伪代码为 `gdl_loss + α * bl_loss`，**α = 0.01**；README 未提及 α 的调度；作者表示是否归一化距离图视数据集而定。README 还说该损失可在多类（ACDC）场景下单独使用；MIDL 2019 最佳论文亚军 — [README](https://github.com/LIVIAETS/boundary-loss)。
  - 数学 [记忆·未核实，需核原文]：
    $\mathrm{Dist}(\partial G,\partial S)=\int_{\partial G}\|y_{\partial S}(p)-p\|^2dp\ \approx\ 2\int_{\Delta S}D_G(q)\,dq = 2\Big(\int_S\phi_G(q)\,dq-\int_G\phi_G(q)\,dq\Big)$，
    其中 $\phi_G$ 为有符号距离（内负外正）。第二项与网络无关，所以 $\mathcal L_B(\theta)=\int_\Omega\phi_G(q)\,s_\theta(q)\,dq$，$s_\theta$ 为前景概率。论文中区域/边界权重是逐 epoch 调度的（$\alpha\mathcal L_R+(1-\alpha)\mathcal L_B$，$\alpha$ 从 1 逐渐减小）[记忆·未核实]，**与 README 的常数 α=0.01 写法不一致**，需核原文。
- **Hausdorff 距离损失（Karimi & Salcudean, arXiv 2019 / IEEE TMI 2020）**：从 CNN 概率图估计 HD 的三种方法：(1) 用分割边界的距离变换；(2) 对真/预测掩码之差做形态学腐蚀；(3) 对概率图施加不同半径的圆形/球形卷积核。在超声、MR、CT 的前列腺、肝、胰腺上测试；综述称它能降低大误差而不损害整体分割表现。Boundary loss 论文批评其距离变换版本计算代价高（每个 epoch 都要对预测重新算距离图）[检索核实] — [arXiv 1904.10030](https://arxiv.org/abs/1904.10030)。发表年份有 2019/2020 两种说法（预印本 vs 期刊），检索结果已指出。
  - 公式 [记忆·未核实]：$\mathcal L_{HD\text{-}DT}=\frac{1}{|\Omega|}\sum_\Omega (p-q)^2\circ(d_p^\alpha+d_q^\alpha)$，$d_p,d_q$ 为预测与 GT 边界的距离图，$\alpha=2$。腐蚀版 $\mathcal L_{HD\text{-}ER}=\frac{1}{|\Omega|}\sum_{k=1}^{K}\sum_\Omega\big((p-q)^2\ominus_k B\big)k^\alpha$。与 Dice 组合为 $\mathcal L=\mathcal L_{HD}+\lambda\mathcal L_{DSC}$。
- **主动轮廓损失（Chen et al., CVPR 2019, "Learning Active Contour Models for Medical Image Segmentation"）**：提出纳入面积与尺寸信息的损失，并在 2000+ 例心脏 MRI 上评测 [检索核实] — [CVF 页面](https://openaccess.thecvf.com/content_CVPR_2019/html/Chen_Learning_Active_Contour_Models_for_Medical_Image_Segmentation_CVPR_2019_paper.html)。二手来源 SAUNet 把它描述为 $\mathcal L_{AC}=\text{Length}+\lambda\,\text{Region}$，区域项以 L1 比较内外均值，且 $\lambda\to0$ 时表现变差 — [SAUNet arXiv 2001.07645](https://arxiv.org/pdf/2001.07645)。后续 ACE 损失加入曲率项（Euler elastica）— [aceloss repo](https://github.com/hilab-git/aceloss)；[arXiv 2011.00526](https://arxiv.org/abs/2011.00526)。
  - 公式 [记忆·未核实]：$\text{Length}=\sum_\Omega\sqrt{|(\nabla u_x)^2+(\nabla u_y)^2|+\epsilon}$，$\text{Region}=\big|\sum_\Omega u\,(c_1-v)^2\big|+\big|\sum_\Omega(1-u)(c_2-v)^2\big|$，监督设定下 $c_1=1,c_2=0$，$v$ 为 GT。注：记忆中为平方，SAUNet 描述为 L1，**存在不一致**，须核原文。
- **Mumford–Shah 损失（Kim & Ye, IEEE TIP 29:1856–1866, 2020）**：核心观察是 softmax 输出与 Mumford–Shah 泛函中的特征函数高度相似；该损失支持半监督与无监督分割 [检索核实] — [arXiv 1904.02872](https://arxiv.org/abs/1904.02872)；[dblp](https://dblp1.uni-trier.de/rec/journals/tip/KimY20.html)。二手来源称半监督版为 MS 损失 + 加权 CE — [arXiv 2104.08623](https://arxiv.org/pdf/2104.08623)。
  - 公式 [记忆·未核实]：$\mathcal L_{MS}=\sum_{n}\int_\Omega|x(r)-c_n|^2\,y_n(r)\,dr+\lambda\sum_n\int_\Omega|\nabla y_n(r)|\,dr$，$c_n=\dfrac{\int x(r)y_n(r)dr}{\int y_n(r)dr}$，其中 $x$ 为图像（或特征），$y_n$ 为 softmax 输出。
- **clDice（Shit, Paetzold et al., CVPR 2021, pp. 16560–16569）**：度量分割掩码与 GT 骨架（以及反向）的重叠，作者证明它在 2D/3D 二值分割中保持拓扑（同伦等价意义下）。soft-clDice 用迭代 min/max-pooling 作为可微的腐蚀/膨胀来计算软骨架；README 建议与 Dice 或 BCE 组合以保证稳定性与体积精度；在血管、道路、神经元等 5 个数据集上提升连通性与体积指标。代码 [github.com/jocpae/clDice](https://github.com/jocpae/clDice) [检索核实] — [arXiv 2003.07311](https://arxiv.org/abs/2003.07311)。
  - 公式 [记忆·未核实]：$T_{prec}=\dfrac{|S_P\cap V_L|}{|S_P|}$，$T_{sens}=\dfrac{|S_L\cap V_P|}{|S_L|}$，$\mathrm{clDice}=\dfrac{2T_{prec}T_{sens}}{T_{prec}+T_{sens}}$，$\mathcal L=(1-\alpha)\mathcal L_{Dice}+\alpha(1-\mathrm{clDice})$。
- **SDF 回归**（如 Xue et al. AAAI 2020 "Shape-aware organ segmentation by predicting signed distance maps"；Ma et al. MIDL 2020 "How distance transform maps boost segmentation CNNs"）[记忆·未核实，本次未检索]：网络回归 $\tanh(\phi_G/\tau)$ 或截断 SDF，用 L1/L2 损失，常配合区域损失。
- **Lovász-Softmax（Berman et al., CVPR 2018）**[记忆·未核实，本次未检索]：用子模集函数的 Lovász 扩展构造 Jaccard 损失的凸替代。对类 $c$ 设误差向量 $m_i(c)=1-f_i(c)$（若 $y_i=c$）或 $f_i(c)$（否则），损失 $\overline{\Delta_{J_c}}(m(c))=\sum_i m_{\pi_i}\,g_i(m)$，$\pi$ 为降序排序，$g_i$ 为 Jaccard 损失的离散增量。
- **Chamfer / OT**：本次未检索到将其用于掩码或边界监督的一手来源（Gap）。下面在 Inferences 中给出数学形式。

### Inferences
- **把 Boundary loss 用于滤波器响应**（最推荐的距离类构件）：$\mathcal L_B=\frac{1}{|\Omega|}\sum_{q}\tilde\phi_{m}(q)\,\hat r\!\uparrow(q)$。$\tilde\phi$ 可按部件尺度归一化（例如除以 $\sqrt{|m|}$），使不同大小部件可比，这是 RQ4 的关键细节，需冻结。它是**线性**于响应的，所以梯度 $\partial\mathcal L_B/\partial\hat r(q)=\tilde\phi(q)$ 为常数场：**外部远处的响应被按距离线性惩罚，内部响应被奖励**。因此它同时惩罚"部件外的虚假响应"（对应锚点中的 false responses），并对 1–2 像素的掩码错位几乎不敏感（错位像素的 $\phi\approx0$）。
- **部件缺失（$m\equiv0$）时**：$\phi$ 无定义。可约定 $\tilde\phi\equiv+c$（任何响应都受罚），这时它退化为 L1 稀疏惩罚；也可只对含该部件的图像施加 $\mathcal L_B$，缺失图像只用区域项。这个选择会影响 RQ1 的"缺失时误响应"指标，必须预先冻结。
- **Boundary loss vs 边界 BCE 是两种不同的"边界监督"**：前者是"**距离加权的区域监督**"，本质上不要求响应在边界处有任何特殊形状；后者要求响应（或其梯度）在轮廓处为高。实验臂 (b) 选哪一种，决定了 (b) 与 (a) 的差异来自"形状/轮廓信息"还是"空间加权"。建议主臂用"边界目标"（BCE/NMS 形式，忠实于题目"从区域掩码提取边界"），Boundary loss 作为补充臂或消融。
- **Hausdorff 损失对小部件不稳定**：HD 由最坏点决定，在 14×14 上一个 cell 的误差就是 16 px。不建议作为主损失，可作为补充评估指标（HD95）。
- **主动轮廓/MS 损失的 Length 项 = 响应的全变分 TV(r)**，在低分辨率上起平滑/紧凑作用。它与"边界监督"方向相反：抑制边界长度，而非对齐边界。可作为"形状先验"消融，不是主臂。
- **MS 损失的另一用法**：把 $x$ 换成图像强度，使响应分区与图像区域一致。这其实是一种"通用图像边缘信息"的注入，可视为对照臂 (c) 的一个变体（图像驱动、无部件语义）。
- **clDice** 只对细长部件（腿、尾、天线类）有意义。RIVAL10 属性中的细长部件需要先核对。在 14×14 上细长结构宽度小于 1 cell，骨架等于整个掩码，clDice 退化。只在高分辨率（≥56）上考虑。
- **Chamfer 形式**（推理）：$d_{CD}(A,B)=\frac{1}{|A|}\sum_{a\in A}\min_b\|a-b\|+\frac{1}{|B|}\sum_{b\in B}\min_a\|a-b\|$。对软响应可写成单向可微形式 $\mathcal L=\sum_q\hat b(q)\,D_{\partial m}(q)\big/\sum_q\hat b(q)$，其中 $D_{\partial m}$ 为到 GT 轮廓的无符号距离图。它就是"Boundary loss 的无符号、边界版"。
- **最优传输形式**（推理）：把响应归一化为概率 $\mu=\hat r/\sum\hat r$，目标为 $\nu=m/\sum m$（或边界版 $\nu=b/\sum b$），$\mathcal L_{OT}=W_1(\mu,\nu)$，用 Sinkhorn 近似（14×14 只有 196 点，可精确求解）。优点是两者**不重叠时仍有有用梯度**（BCE/Dice 没有），适合训练初期或严重错位的掩码。缺点是归一化丢失了"响应强度"，部件缺失时需另加强度项。
- **共同的尺度问题**：所有距离类损失都必须确定距离的单位（输入像素 vs 特征 cell）和归一化方式（按图像对角线、按部件等效半径 $\sqrt{|m|/\pi}$）。不同选择会改变"大小部件之间的权重"，直接影响 RQ4 结论。

### Gaps
- 各损失的原文公式（Boundary loss 的 α 调度、ACL 的 L1/L2、Karimi 的 α）未能逐式核对。
- 没有找到 Chamfer/OT 用于分割掩码监督的一手文献（本次未检索），以上为推理。
- 没有找到在分类 CNN 的**中间层滤波器**上使用距离类损失的直接先例。

---

## Q4. 分辨率与小目标：下采样掩码到低分辨率特征图、软/保面积下采样、边界带、多尺度监督、上采样响应；小目标退化的定量证据

### Takeaway
在 stride-16（14×14）特征图上，一个输入面积为 $A$ 的部件只覆盖约 $A/256$ 个 cell；边界带的最小宽度是 1 cell = 16 px。所以对面积小于约 $(2\times16)^2$ px 的部件，"边界"与"区域"在特征图上几乎重合，边界监督只能在**上采样后的响应**上才有可区分的信息。可引用的定量证据主要来自 Gated-SCNN（细小物体 IoU +7%，架构 + 损失合计）和 Boundary IoU 的尺度论证（内部像素 ∝ 尺寸²、边界像素 ∝ 尺寸）。本次没有找到针对"部件掩码下采样到 14×14 后的信息损失"的直接定量研究，这是本项目可以自己量化的空白。

### Cited Findings
- Mask IoU 中内部像素数随物体尺寸平方增长、边界像素数线性增长，所以大物体的 Mask IoU 由内部主导、对边界误差不敏感；Boundary IoU 只计 $d$ 带内像素以修正此偏差，并且对小物体不过度惩罚 [检索核实] — [Boundary IoU](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)；[Metrics Reloaded](https://arxiv.org/pdf/2206.01653)。
- Gated-SCNN 对更细、更小的物体增益最大（IoU 最多 +7%），并产生更锐利的边界 [检索核实] — [Gated-SCNN](https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf)。
- Boundary loss 的动机正是"极小前景"：区域损失在高度不平衡下各类数值相差数个数量级，影响训练 [检索核实] — [Kervadec PMLR](https://proceedings.mlr.press/v102/kervadec19a.html)。
- HED/BDCN/RCF 的多尺度侧输出与尺度分解监督（见 Q1）是"多尺度监督"的主要先例 — [PiDiNet 表](https://github.com/hellozhuo/pidinet)。
- Zhang et al. "Interpretable CNNs"（CVPR 2018）在高层卷积层的每个滤波器上加损失，使其对一个物体部件响应，**不需要部件标注**。损失是特征图与模板 $T$ 的互信息，鼓励类间激活低熵与空间激活低熵；每个滤波器有 $n^2$ 个位置模板 $T_{\mu_1},\dots,T_{\mu_{n^2}}$，前向时按特征图选择正模板作为掩码 [检索核实] — [CVPR 2018 PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_Interpretable_Convolutional_Neural_CVPR_2018_paper.pdf)；[TPAMI 扩展 arXiv 1901.02413](https://arxiv.org/abs/1901.02413)。这说明"部件滤波器 + 空间模板"在 $n\times n$（低分辨率）特征图上是可行的既有范式（锚点文献 [3]）。
- Network Dissection（锚点文献 [4]）把激活图**双线性上采样**到掩码分辨率，按逐单元的高分位阈值（top 0.5%）二值化，再与概念掩码算 IoU [记忆·未核实；本次检索未覆盖]。

### Inferences
- **下采样方式决定目标的数学性质**（推理）：
  - 最近邻 / 中心采样：二值、面积不守恒；小部件可能整体消失（中心未落入部件）。
  - **面积（平均池化）下采样** $m_\downarrow(c)=\frac{1}{|c|}\sum_{q\in c}m(q)$：保总面积，$\sum_c m_\downarrow(c)\,|c|=|m|$，目标是 $[0,1]$ 的软标签（等于 cell 内部件覆盖率）。BCE 对软标签仍是适当评分规则，最优 $\hat r=m_\downarrow$。**推荐作为区域臂的默认**，保证小部件不消失。
  - max-pool 下采样：任何接触即为 1，面积系统性膨胀，偏向召回。
  - 三者在 val 上的选择必须在看结果前冻结，并对 (a)/(b)/(c) 一致。
- **边界目标的分辨率问题**（推理）：在 14×14 上直接从 $m_\downarrow$ 计算 $|\nabla m_\downarrow|$，得到的"边界"宽度至少 1–2 cell。对等效直径小于约 2 cell（≈32 px @224）的部件，边界带 ⊇ 区域，(b) 与 (a) 的目标几乎相同。因此：
  1. 在高分辨率（112 或 224）上提取边界 $b=\mathrm{band}_w(\partial m)$，再把**响应双线性上采样**到同一分辨率计算边界损失。上采样是线性的，梯度可回传到 14×14。
  2. 双线性上采样后 $r\!\uparrow$ 是分片双线性函数，$|\nabla r\!\uparrow|$ 在每个 cell 内近似分片线性。"边界"能达到的定位精度受 stride 限制，但**阈值等值线** $\{r\!\uparrow=\tau\}$ 可达亚 cell 精度（类似亚像素边缘定位）。因此 "level set 跟随轮廓" 比 "梯度峰跟随轮廓" 更适合低分辨率响应。
  3. 若模型允许，在 layer3（28×28, stride 8）放部件滤波器，相当于 HED 的较浅侧输出，可改善小部件。但必须对三个臂一致，否则违反容量匹配。
- **部件大小的理论缩放**（推理）：对固定形状，周长 $P\propto\sqrt A$，所以边界像素占比 $\frac{w\,P}{A}\propto\frac{w}{\sqrt A}$。小部件的边界项相对占比更大；而在固定 $\beta$ 加权下，小部件的边界损失与区域损失更强相关。由此可预测：**边界监督相对区域监督的"额外信息量"随部件尺寸增大而增加；对极小部件趋近于零，甚至因下采样噪声而有害**。这是 RQ4 的一个可证伪预测，可冻结进协议。
- **按特征 cell 计量部件大小**：用 $n_{cell}=|m|/s^2$（$s$ = stride）作为主分层变量，比按输入像素更能反映"在滤波器上是否可见"。建议分箱：$n_{cell}<1$、$1$–$4$、$4$–$16$、$>16$（具体边界在看结果前按 train 分布的分位数冻结）。

### Gaps
- 没有找到针对"部件/概念掩码下采样到 7×7 / 14×14 时的定位精度上界或信息损失"的直接定量研究。
- 没有找到 RIVAL10 部件掩码的尺寸分布统计（需在本项目数据上自行计算）。
- COCO AP_small 与 AP_large 差距等经典证据本次未检索，未引用。

---

## Q5. 如何度量标注掩码的边界质量，以及如何按部件大小分层

### Takeaway
没有现成的"掩码边界质量"标准指标，但可以由已有工具组合：(1) **掩码轮廓与图像梯度的一致性**（沿轮廓法向的梯度对比度）；(2) **轮廓 vs 图像边缘的 Boundary F-score**（BSDS 风格容差匹配，边缘由 Canny/PiDiNet 提供）；(3) **STEAL/SEAL 式对齐位移量**（对齐算法需要把轮廓挪多远）；(4) **形状规则性**（紧致度、连通分量数、粗糙度）；(5) **扰动下的自一致性**。这些都应在 train/val 上计算并分箱，作为 RQ4 的"边界质量"自变量，而不能在 test 上调。

### Cited Findings
- STEAL 用主动对齐把噪声人工边界挪向真实物体边界，并用于精修粗 Cityscapes 标注 [检索核实] — [STEAL](https://openaccess.thecvf.com/content_CVPR_2019/papers/Acuna_Devil_Is_in_the_Edges_Learning_Semantic_Boundaries_From_Noisy_CVPR_2019_paper.pdf)。SEAL 自动精修噪声标注 [检索核实] — [SEAL](https://research.nvidia.com/publication/2018-09_simultaneous-edge-alignment-and-learning)。二者的"精修位移"可直接作为原标注质量的度量（推理见下）。
- Boundary IoU 的参数 $d$ 控制对轮廓歧义的容忍度 [检索核实] — [Boundary IoU](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)。
- PiDiNet 仓库使用 BSDS500 MATLAB 边缘评测工具箱（ODS/OIS/AP，容差匹配）[检索核实] — [PiDiNet repo](https://github.com/hellozhuo/pidinet)。BSDS 的容差为图像对角线的 0.0075，并通过二分匹配计算 P/R/F（Martin et al. 2004；Arbeláez et al. TPAMI 2011）[记忆·未核实]。
- UAED 用多标注之间的方差度量"边缘歧义" [检索核实] — [UAED](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_The_Treasure_Beneath_Multiple_Annotations_An_Uncertainty-Aware_Edge_Detector_CVPR_2023_paper.html)。

### Inferences（建议的度量定义，均为本项目可实现的操作化，需在协议中冻结）
- **Q_grad（轮廓梯度对比）**：$Q_{grad}=\dfrac{\frac{1}{|\partial m|}\sum_{p\in\partial m}|\partial_{\vec n}(G_\sigma*I)(p)|}{\frac{1}{|B_{in}\cup B_{out}|}\sum_{q\in B_{in}\cup B_{out}}|\nabla(G_\sigma*I)(q)|}$，其中 $B_{in}/B_{out}$ 是轮廓内外距离 $[w_1,w_2]$ 的带。比值 >1 表示轮廓落在图像强边缘上。也可用"沿法向位移 $t\in[-\delta,\delta]$ 时平均梯度的峰位置 $t^*$"作为**偏移量估计**，$|t^*|$ 越小质量越高。
- **Q_BF（边界 F-score vs 图像边缘）**：以 Canny 或 PiDiNet 边缘图为参照，在容差 $\delta$ 内与 $\partial m$ 做二分匹配，得到 $P_b$（轮廓上有图像边缘支撑的比例）与 $R_b$。**只用 $P_b$**，因为部件内部纹理边缘会拉低 $R_b$，这与掩码质量无关。
- **Q_align（对齐位移）**：运行一次 STEAL 式水平集演化或 SEAL 式局部指派（以图像边缘强度为 $g$），记录平均位移 $\bar\delta$ 与 Boundary IoU(原掩码, 对齐后掩码)。
- **Q_shape（形状规则性）**：紧致度 $4\pi A/P^2$；凸度 $A/A_{hull}$；粗糙度 $P/P_{hull}$；连通分量数与孔洞数（欧拉数）；平均每部件碎片数。过度碎片化或多孔的掩码不适合提取边界（对应锚点"after checking their suitability"）。
- **Q_stab（下采样稳定性）**：比较 $m$ 与 $\mathrm{up}(\mathrm{down}(m))$ 的 IoU / Boundary IoU。这直接量化"该部件在 14×14 上能保留多少几何"，是**大小 × 分辨率**交互的最直接代理。
- **分层设计**：主变量为部件大小（$n_{cell}$ 分箱，见 Q4）× 边界质量（$Q_{grad}$ 或 $Q_{BF}$ 的 train 分位数三分箱），每格报告 (b)−(a) 与 (c)−(a) 的配对差及 CI。两变量可能相关（小部件 $Q_{grad}$ 噪声更大），需报告它们的相关系数，或用回归 $\Delta=\beta_0+\beta_1\log n_{cell}+\beta_2 Q+\beta_3\log n_{cell}\cdot Q$ 分离效应。
- **可控的边界质量操作**（RQ4 的干预式证据，强于观察式分层）：对训练掩码施加已知强度的扰动（随机弹性形变、膨胀/腐蚀 $k$ px、多边形简化），在 val 上看 (b) 的增益如何随扰动强度衰减。这把"边界质量"从观察变量变成实验变量。

### Gaps
- 没有找到专门评估"分割/部件掩码轮廓与图像边缘一致性"的标准文献指标；以上为组合推理。
- BSDS 评测容差与匹配细节未能核对原文。
- RIVAL10 掩码的生成方式（人工/半自动、多边形或像素级）未在本次检索中核实，它会直接影响边界质量的预期（建议用 `lit-review` 核对 RIVAL10 论文与官方发布）。

---

## Q6. 理论：边界监督与匹配滤波/导数滤波、梯度域（Poisson/散度定理）关系、边界监督相对区域监督的增量信息、形状 vs 纹理偏置

### Takeaway
从散度定理看，**区域指示函数的分布梯度正是边界上的法向测度**：$\nabla\mathbb 1_A=-\vec n_A\,\mathcal H^1\llcorner\partial A$。因此"有符号的边界法向场"与区域掩码在信息上**等价（相差常数，可由 Poisson 方程恢复）**；边界监督并不带来区域里"没有的"信息，它改变的是**损失的度量**：从 $L^2$（低频主导）变为 $H^1$ 半范数（按 $|\omega|^2$ 加权、高频主导），以及（若用无符号、薄目标、类别平衡）对轮廓附近像素的重加权。所以 RQ1/RQ3 的关键对照是：**边界增益是否超过一个"按边界带重加权的区域损失"**。形状偏置方面，Geirhos 2019 表明 ImageNet CNN 偏向纹理、可通过训练数据改为偏形状；边缘图预训练可提高形状偏置，但不一定提升鲁棒性。这为 RQ2/RQ5 提供了可测的副作用指标。

### Cited Findings
- **匹配滤波视角**：锚点文献 [2]（Stankovic & Mandic 2023, IEEE TSMC）把 CNN 运算解释为匹配滤波；锚点文献 [1] 讨论领域知识对可解释性与效率的作用（见 RESEARCH_ANCHOR §1；本次未重新检索其内容）。
- **PiDiNet**：差分卷积（导数型核）在边缘检测上高效，且可推广到识别任务 [检索核实] — [PiDiNet repo](https://github.com/hellozhuo/pidinet)。
- **Geirhos et al., ICLR 2019**：ImageNet 训练的 CNN 强烈偏向纹理而非形状，这与人类行为证据相反（"有大象纹理的猫，对 CNN 是大象，对人仍是猫"）。同一 ResNet-50 在 Stylized-ImageNet 上训练可学到基于形状的表征；形状偏置更高的网络对多种图像失真更鲁棒 [检索核实] — [arXiv 1811.12231](https://arxiv.org/abs/1811.12231)；[ICLR 2019 oral](https://iclr.cc/virtual/2019/oral/1165)。
- **Hermann, Chen & Kornblith（NeurIPS 2020, "Origins and Prevalence of Texture Bias"）**：颜色扰动、噪声、模糊等自然化增强显著降低纹理偏置，随机裁剪增加纹理偏置；最重要的因素是数据本身 [检索核实] — [arXiv 1911.09071](https://arxiv.org/abs/1911.09071)。
- **Edge-map 训练与形状偏置**：在 RCF 提取的边缘图上预训练 CNN 可提高形状偏置，但**不能稳定提升**对常见失真的鲁棒性；把边缘信息与风格化结合（"Stylized Edges"，不含纹理）时形状偏置最大；作者强调形状偏置与鲁棒性之间只是相关、非因果 [检索核实] — [arXiv 2104.09789](https://arxiv.org/abs/2104.09789)。另有 CVPR 2023 "Edges to Shapes to Concepts: Adversarial Augmentation for Robust Vision"（Tripathi et al.）利用边缘/形状做对抗增强 [检索核实，仅标题与出处] — [CVPR 2023 PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Tripathi_Edges_to_Shapes_to_Concepts_Adversarial_Augmentation_for_Robust_Vision_CVPR_2023_paper.pdf)。
- **Gated-SCNN** 把"区域预测梯度 ≈ GT 边界"写成显式正则，并让 shape stream 专门处理边界信息，对细小物体增益最大 [检索核实] — [Gated-SCNN](https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf)。

### Inferences（理论推导，属于推理，未见文献对本设定给出同样的陈述）
- **散度定理/分布梯度**：对有界、轮廓可求长的部件 $A\subset\mathbb R^2$ 与任一光滑向量场 $\varphi$，有 $\int_A\nabla\!\cdot\varphi\,dx=\int_{\partial A}\varphi\cdot\vec n_A\,d\mathcal H^1$。等价地，$\langle\nabla\mathbb 1_A,\varphi\rangle=-\int_{\partial A}\varphi\cdot\vec n_A\,d\mathcal H^1$，即 $\nabla\mathbb 1_A=-\vec n_A\,\mathcal H^1\llcorner\partial A$（$\vec n_A$ 为外法向）。且 $|D\mathbb 1_A|(\Omega)=\mathrm{Per}(A)$（周长 = 指示函数的全变分）。平滑后 $|\nabla(G_\sigma*\mathbb 1_A)|$ 是集中在 $\partial A$ 附近、宽度约 $\sigma$ 的带，这正是"从区域掩码提取边界"的连续版。
- **Poisson 关系**：若给定有符号的边界场 $\vec v=\nabla m$（分布意义），则 $\Delta m=\nabla\!\cdot\vec v$，在 $\Omega$ 上解 Poisson 方程（加边界条件 $m|_{\partial\Omega}=0$）可唯一恢复 $m$。所以**有符号边界 ≡ 区域**（信息等价）。题目中"从区域掩码提取的边界"通常是**无符号**的 $|\nabla m|$ 或 $\mathrm{band}(\partial m)$，丢失了内外符号，信息**严格少于**区域；它的价值只能来自损失的几何/频率加权与优化动力学，而不是新信息。由此推出一个必须的对照：**(a′) 区域损失 + 按边界带加权**（如 U-Net 的边界权重图思想），用于区分"边界目标"与"边界附近像素加权"。这对 RQ3 的解释至关重要。
- **频域解释**：对响应 $r$ 与目标 $m$，$\|r-m\|_{L^2}^2=\sum_\omega|\hat r(\omega)-\hat m(\omega)|^2$；$\|\nabla r-\nabla m\|_{L^2}^2=\sum_\omega|\omega|^2|\hat r(\omega)-\hat m(\omega)|^2$。所以"响应梯度跟随边界梯度"的监督是**高通加权的区域监督**（$H^1$ 半范数）；区域 BCE/L2 由低频（形状粗轮廓、面积）主导。边界监督相当于强调**高频（形状细节）误差**。在 14×14 上可表示的最高频率是 Nyquist $\pi/s$，所以高频强调的作用上限受 stride 约束；这与 Q4 的结论一致，即大部件受益空间更大。
- **匹配滤波视角**：线性滤波器 $w$ 对输入块 $x$ 的响应 $\langle w,x\rangle$ 在 $x\propto w$ 时最大（Cauchy–Schwarz）。区域监督要求滤波器在部件内部"处处高响应"，最优匹配模板接近部件外观的平均（低通/"blob"型）。边界监督要求在轮廓处响应高或响应梯度大，最优模板接近部件边缘的方向导数（零均值、带通型，类似 Gabor/DoG）。**可检验的预测**：边界监督后，部件滤波器（或其感受野的有效线性近似，如梯度×输入的平均）的 DC 分量下降、高频能量比上升、方向选择性上升。这可作为 RQ1/RQ3 的机制证据，也与 PiDiNet 的"差分核"结论呼应。
- **对照 (c)（通用图像边缘）的理论角色**：图像边缘目标 $e=|\nabla(G_\sigma*I)|$ 是**图像**的导数，而部件边界 $b=|\nabla(G_\sigma*m)|$ 是**标签**的导数。(c) 推动滤波器成为通用导数检测器（与类别无关），(b) 推动它成为"部件特定的导数检测器"。若 (b)≈(c)>(a)，增益来自"高频/导数归纳偏置"而非部件几何；若 (b)>(c)≈(a)，增益来自部件特定几何。这正是 RQ2 的判别逻辑。为保证匹配，(c) 的目标应在**像素密度（正样本比例）与带宽**上与 (b) 匹配；可以只取部件 bbox 附近的图像边缘作为更严的对照，但这会泄露部件位置信息，需在协议中说明取舍。
- **形状偏置作为副作用指标**：边界监督可能把滤波器推向形状/轮廓特征。可在 RIVAL10 上做小规模 cue-conflict（风格迁移）测试或高频/低频滤波测试，测量 (a)/(b)/(c) 的形状偏置差异，作为 RQ5 的下游诊断。Bosch 2021 的结果提示：形状偏置上升**不必然**带来鲁棒性或分类收益，这应作为先验预期写入协议。
- **边界监督可能"有害"的理论情形**：(i) 无符号边界目标使滤波器对部件外侧的轮廓（如背景与部件相邻的结构）也高响应，增加"部件缺失时"的误响应，这与锚点所关心的"区分部件与周围结构"正好相反；(ii) 小部件上边界带 ⊇ 区域，造成冗余甚至冲突的梯度（区域 BCE 要求内部 = 1，边界 BCE 的负样本可能落在部件内部）；(iii) 粗掩码的轮廓误差在 $H^1$ 加权下被放大。这三点构成 "when boundary supervision hinders" 的可检验假设。

### Gaps
- 没有找到直接论证"边界监督相对区域监督的信息增量（散度定理 / Poisson 视角）"的文献；以上为推理，需由导师或数学审阅确认。
- 没有找到"在中间层滤波器上施加边界/边缘监督后形状偏置如何变化"的直接实证研究。
- 锚点文献 [1][2] 的具体数学内容本次未检索，未能确认其中是否已有导数滤波/边界的论述（建议 `lit-review` 时读取）。
