# RESEARCH ANCHOR：研究锚点（所有 research 由此出发）

> **地位**：本文件是本仓库的最高层研究定义。所有计划、实验、代码、写作都必须能追溯到这里的 §1 原文。
> **修改规则**：§1 是导师给出的题目原文，**一字不改**。§2–§5 是我们的操作化解读，只能通过 §6 追加带日期的修订来改，不得静默改写。
> 与本文件冲突的任何文档（包括 `docs/` 下 FATE 时期的文档）一律以本文件为准。
> 建立日期：2026-11-27。

---

## §1 题目原文（逐字保留，不得改动）

**Project title: Interpretable CNNs: Learning Object-Part Selective Filters with Boundary Supervision**

This project is suited for a highly motivated student interested in machine learning, signal processing and computer vision. It combines mathematical reasoning, practical implementation and controlled experiments.

Convolutional neural networks (CNNs) can achieve strong classification performance, yet the meaning of individual filter responses is often difficult to establish. Domain knowledge can guide interpretable and efficient CNN design [1], while matched filtering provides a signal processing interpretation of CNN operations [2]. Work on interpretable filters and semantic concepts [3,4] further motivates studying what individual filters represent. Spatial supervision associates responses with annotated parts, but region alignment alone leaves open whether the filters distinguish those parts from surrounding structures. This project asks whether explicit part-boundary supervision improves both localisation and recognition beyond region supervision alone.

Building on an existing concept-filter model, the student will investigate boundary-aware training for visual object parts such as ears, beaks and wheels. Object part boundaries will be extracted from existing region masks after checking their suitability for the selected parts. Drawing on edge-detection ideas [5], the training objective will encourage filter responses to follow part geometry. The investigation will examine how object boundary supervision interacts with region supervision and whether its benefits depend on part size or boundary quality.

The student will establish a region-supervised baseline on RIVAL10 [6], then compare region supervision alone with region supervision augmented by either part-boundary or generic image-edge targets. The comparisons will use the same annotated images, data splits, model capacity and training budgets. The image-edge control will help distinguish the value of part-specific boundaries from that of general edge information. The experiments will be organised into a reproducible training and evaluation pipeline.

The primary evaluation will measure object part localisation and recognition, including false responses when a part is absent. Classification performance will assess the downstream cost and benefits. Suppressing selected filters and similarly active control filters will provide an additional diagnostic of classification dependence. Expected outcomes include a working prototype, visualisations, and a quantitative account of when boundary supervision helps or hinders part-selective learning.

Necessary skills: Linear Algebra, Python, PyTorch.
Useful skills: Convolutional Neural Networks, Image Processing, Optimisation, experience working in a Linux environment.

**References**

1. Xing, H., Li, S., Zhao, X., Davies, H.J., Stankovic, L. and Mandic, D.P., 2026. Demystifying CNNs: The Role of Domain Knowledge in Enhancing Interpretability and Efficiency [Lecture Notes]. *IEEE Signal Processing Magazine*, 43(4), pp.99–110. doi: 10.1109/MSP.2026.3674060.
2. Stankovic, L. and Mandic, D., 2023. Convolutional Neural Networks Demystified: A Matched Filtering Perspective-Based Tutorial. *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, 53(6), pp.3614–3628. doi: 10.1109/TSMC.2022.3228597.
3. Zhang, Q., Wu, Y.N. and Zhu, S.-C., 2018. Interpretable Convolutional Neural Networks. In *CVPR*, pp.8827–8836.
4. Bau, D., Zhou, B., Khosla, A., Oliva, A. and Torralba, A., 2017. Network Dissection: Quantifying Interpretability of Deep Visual Representations. In *CVPR*, pp.6541–6549.
5. Xie, S. and Tu, Z., 2015. Holistically-Nested Edge Detection. In *ICCV*, pp.1395–1403.
6. Moayeri, M., Pope, P., Balaji, Y. and Feizi, S., 2022. A Comprehensive Study of Image Classification Model Sensitivity to Foregrounds, Backgrounds, and Visual Attributes. In *CVPR*, pp.19087–19097.

---

## §2 核心问题与研究问题（操作化，可经 §6 修订）

**核心问题**：在区域（region）监督之外，显式的部件边界（part-boundary）监督能否同时提升部件滤波器的**定位**与**识别**？

| 编号 | 研究问题 | 对应原文 |
|---|---|---|
| RQ1 | 区域+部件边界 相对 仅区域，是否提升部件定位与识别（含部件缺失时的误响应）？ | "improves both localisation and recognition beyond region supervision alone" |
| RQ2 | 增益是否特定于**部件边界**，而不是任何边缘信息都能带来？（区域+通用图像边缘 对照） | "distinguish the value of part-specific boundaries from that of general edge information" |
| RQ3 | 边界监督与区域监督如何相互作用（权重、互补或冲突）？ | "how object boundary supervision interacts with region supervision" |
| RQ4 | 增益是否依赖**部件大小**与**边界质量**？ | "whether its benefits depend on part size or boundary quality" |
| RQ5 | 对分类的代价/收益；分类是否依赖这些部件滤波器（抑制选定滤波器 vs 活跃度相近的对照滤波器）？ | "downstream cost and benefits"；"suppressing selected filters and similarly active control filters" |

## §3 实验设计骨架（操作化，可经 §6 修订）

**基座**：在"已有的 concept-filter 模型"上做（原文 "Building on an existing concept-filter model"）。该模型具体指什么**尚未确认**（见 §5 Q1）。

**数据**：RIVAL10 [6]。部件取自其局部属性掩码，候选包含 ears / beak / wheels 等（原文举例）。具体部件子集需在**检查掩码对边界提取的适用性之后**确定（原文 "after checking their suitability"）。属性列表、掩码格式、划分以官方发布为准，待核对。

**主比较臂**（同一批标注图像、同一划分、同一模型容量、同一训练预算）：

| 臂 | 监督目标 | 作用 |
|---|---|---|
| `cls` | 仅分类（参考线，可选） | 衡量空间监督本身的作用 |
| `R` | 分类 + 区域监督 | **基线**（原文 "region-supervised baseline"） |
| `R+B` | 分类 + 区域 + 部件边界 | 被检验的方法 |
| `R+E` | 分类 + 区域 + 通用图像边缘 | 边缘对照：区分"部件特定边界"与"一般边缘信息" |

**公平性约束**：`R+B` 与 `R+E` 的边缘目标在像素预算（边界像素量/带宽）上应可比，否则差异可能来自监督量而非监督内容。具体匹配方式在冻结验收单时确定。

**边界目标**：从区域掩码提取（如形态学梯度/边界带），借鉴 HED [5] 的思路（如类别平衡的逐像素损失、侧输出），鼓励滤波器响应贴合部件几何。分辨率处理要防止小部件在特征图上消失（FATE 时期已发现：224 输入、14×14 特征图上直径不足一个特征格的部件 100% 消失，见 `results/small_part_vanish.md`）。

**分层分析**：按部件大小、边界质量分箱报告（RQ4）。

## §4 评估（操作化，可经 §6 修订）

| 层级 | 指标（候选） | 对应原文 |
|---|---|---|
| 主评估：定位 | 滤波器响应与部件掩码的 IoU / 指向准确率 / 边界贴合度 | "object part localisation" |
| 主评估：识别 | 由滤波器响应判断部件是否存在（AP / AUROC） | "recognition" |
| 主评估：误响应 | 部件缺失时的误报率（阈值只在验证集确定） | "false responses when a part is absent" |
| 下游 | 分类 Top-1 | "downstream cost and benefits" |
| 诊断 | 抑制选定部件滤波器 vs 抑制**活跃度相近**的对照滤波器后的分类下降之差 | "similarly active control filters" |
| 交付 | 可复现训练/评估管线、可视化、"何时有益/有害"的定量说明 | "Expected outcomes" |

统计：≥3 个种子，配对 bootstrap 置信区间；阈值与超参只在 train/val 上确定，test 只出最终结果。

## §5 未决问题（需要导师或数据确认）

- **Q1**："existing concept-filter model" 具体是哪个模型/代码库？（可能来自导师组 [1][2] 的工作；FATE 时期仓库里的模型是我们自建的，**不等于**这个基座。）
- **Q2**：部件集合：只用原文举例的 ears/beaks/wheels，还是 RIVAL10 全部局部属性中通过适用性检查的那些？
- **Q3**：通用图像边缘的来源（Sobel/Canny/预训练 HED）及是否限制在物体区域内。
- **Q4**：区域监督与边界监督的损失形式是否沿用基座模型的定义。
- **Q5**：算力（Imperial HPC 队列、GPU 型号）与时间线。

## §6 修订记录（只追加，不删改）

| 日期 | 修订 | 理由 |
|---|---|---|
| 2026-11-27 | 建立本锚点。题目从 FATE-CNN（LCMV 零陷读出 + 遮挡沉默）转为本题。FATE 的代码与评估管线作为可复用资产保留，其主张与验收单（`docs/01`、`docs/07`）**不再约束本题**。 | 导师给出正式题目 |
