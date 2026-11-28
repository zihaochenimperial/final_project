# 投稿定位与评估严谨性：边界监督部件滤波器（RIVAL10）

> 调研日期：2026-11-28。检索方式：只用 WebSearch（本会话网络策略拦截了 ccf.atom.im、scholat.com 等站点的 WebFetch，因此**没有直接打开 CCF 官方第七版 PDF**）。所有 CCF 类别都来自二手整理站点或博客，引用前必须对照 ccf.org.cn 官方 PDF 核实。
> 服务的 RQ：RQ1–RQ5 的评估设计（RESEARCH_ANCHOR §2）与投稿定位。本文件只是文献/信息调研，不含实验结果。

## 问题 1：CCF 目录中的相关会议和期刊类别（以最新版为准）

### Takeaway
最新的是 **CCF 第七版目录，2026 年 3 月正式发布**，取代 2022 年第六版。和本课题相关的变化有三处，都来自二手来源，需要核实：**ICLR 首次收录并直接列为 A 类**，**IJCAI 从 A 降为 B**，**TMM 从 B 升为 A**。ECCV 仍为 B，ICCV/CVPR/NeurIPS/ICML/AAAI 仍为 A，ICASSP 仍为 B，BMVC 与 ICIP 为 C；TNNLS、PR、Neural Networks 为 B，TCSVT 为 B，TIP 为 A。WACV、IEEE TSP、IEEE SPM 的类别没有查到。

### Cited Findings
- 第七版的调整工作于 2025 年 4 月启动，原则是"在既有基础上微调"，领域划分和类别体系不变。与 2022 版相比，新增期刊 14 个、会议 23 个，升级期刊 6 个、会议 5 个，移除会议 1 个，降级会议 2 个、期刊 1 个（CCF 官网口径）。—— [CCF 学术评价栏目](https://www.ccf.org.cn/Academic_Evaluation/By_category/)；[journalcompass 第七版变化汇总](https://journalcompass.com/conferences/ccf-2026-changes.html)
- 发布日期各来源说法不一：有的说 2026-03-05 发布公示版，有的说 2026-03-31 发布正式版、4 月 9 日发布勘误。另有一篇 CSDN 博客给出"新增期刊 19、会议 19"，与官网数字不一致，应以官网为准。—— [Unionpub](https://www.unionpub.cn/keyan/20260306.html)；[CSDN 整理版](https://blog.csdn.net/myTomorrow_better/article/details/159170274)；[CSDN 正式版附 PDF](https://blog.csdn.net/ZHHHHH15/article/details/160300323)
- **ICLR：第七版新收录，直接列为 A 类**（此前六版都没有收录）。**IJCAI 从 A 降为 B**。NeurIPS 保持 A。—— [CSDN：ICLR 升 A、IJCAI 降 B](https://blog.csdn.net/weixin_47196664/article/details/159933836)；[雷锋网](https://m.leiphone.com/category/private/BsWhsRADNDb91lq6.html)；[知乎解读](https://zhuanlan.zhihu.com/p/2017657097014256867)
- **ECCV 仍为 B 类**（2022 版也是 B）。**ICCV 为 A**，与 CVPR、ICML、NeurIPS、AAAI、ACL 同列。人工智能领域共 43 个会议，其中 A 类 7 个、B 类 14 个、C 类 22 个。—— [journalcompass AI 领域](https://journalcompass.com/conferences/field/ai.html)；[知乎解读](https://zhuanlan.zhihu.com/p/2017657097014256867)
- **ICASSP 为 B**（2022 版和 2026 版相同，属计算机图形学与多媒体领域）；**ICIP 为 C**；**BMVC 为 C**（2022 版也是 C，归在 AI 领域）。—— [journalcompass 会议全表](https://journalcompass.com/conferences.html)；[journalcompass AI 领域](https://journalcompass.com/conferences/field/ai.html)
- **TMM 从 B 升为 A**；一份对照表把 **TIP 列为 A**、**TCSVT 列为 B**。—— [Unionpub：TMM 升 A](https://www.unionpub.cn/keyan/20260306.html)；[CSDN 期刊公示](https://blog.csdn.net/Accept_Published/article/details/158840597)
- **TNNLS、Pattern Recognition、Neural Networks 为 AI 领域 B 类期刊**（第七版）。—— [CSDN：AI 领域 B 类期刊](https://blog.csdn.net/qq_36396104/article/details/156727249)；[Ying Zhang 单页版 2026 目录](http://ying-zhang.cn/misc/2026-ccf-list/)
- 深圳大学有一份"2026 年"目录 PDF，用黄色标新增、红字标从第六版晋级，可作为核对用的镜像。—— [szu.edu.cn PDF](https://csse.szu.edu.cn/staff/CCF/International_Recommended_Directory.pdf)

### Inferences
- 对本课题，**CCF-A 的现实选项**是 CVPR / ICCV / NeurIPS / ICLR（新 A）/ AAAI，期刊是 TPAMI / IJCV / TIP / TMM（新 A）。**CCF-B 的稳妥选项**是 ECCV、IJCAI（新 B，仍是顶会品牌）、ICASSP（信号处理定位最自然）、TNNLS、PR、Neural Networks、TCSVT。BMVC 只有 C，适合做早期验证，不适合作为 B 类目标。
- 按我背景知识中的 2022 版（本次**未核实**第七版）：TPAMI、IJCV 为 A（AI 领域），ACM MM 为 A（多媒体领域）。考虑到"在既有基础上微调"的原则，大概率没变，但仍需查官方 PDF。
- 信号处理定位（导师组参考文献 [1] 是 IEEE SPM，[2] 是 IEEE TSMC:Systems）：CCF 是计算机学会目录，**IEEE TSP / SPM 很可能不在目录中**（本次未查到）。若毕业或评审要求 CCF 类别，SP 期刊可能"不计分"，需要用户向学校核对认可口径。ICASSP（B）是 SP 定位下唯一明确的 CCF 会议。
- ICLR 列为 A、IJCAI 降为 B，意味着二手站点上依据 2022 版做的"ICLR 无类别 / IJCAI 为 A"之类说法已经过时。

### Gaps
- 未能直接打开 CCF 官方第七版 PDF（网络策略拦截），所有类别都是二手来源。需要人工打开 ccf.org.cn 或深圳大学镜像 PDF 逐条核对，尤其是 ICLR、IJCAI、TMM 这几处变动，以及 TIP、TCSVT。
- WACV 的 CCF 类别未查到（据我记忆，2022 版没有收录 WACV，但本次未核实）。
- IEEE TSP、IEEE SPM、IEEE TSMC:Systems、Elsevier Signal Processing 是否在目录中、属于哪一类，均未查到。
- 第七版中 TPAMI、IJCV、ACM MM 的类别本次未直接核实。

## 问题 2：2026–2027 截稿时间

### Takeaway
现在是 2026-11-28。**CVPR 2027（11/16）、ICASSP 2027（9/23）、AAAI-27（7/28）都已截稿**，ECCV 2026 已经开过（下一届 ECCV 2028 预计 2028 年 3 月左右截稿）。**近期可投**的是：IJCAI 2027（1/11，官方日期）→ ICCV 2027（约 3 月初，估计）→ NeurIPS 2027（约 5 月中下旬，估计）→ AAAI-28（约 2027 年 7–8 月，按往年周期推断）→ ICASSP 2028（约 2027 年 9 月，推断）→ CVPR 2028（约 2027 年 11 月，推断）。

### Cited Findings
- **CVPR 2027**：论文登记 2026-11-10 AoE，正文截稿 **2026-11-16 AoE（UTC-12）**，补充材料 11-23；官方声明截稿日期不会更改。OpenCurious 给出的 11/13 是按上届推算的估计值。—— [CVPR 2027 CFP](https://cvpr.thecvf.com/Conferences/2027/CallForPapers)；[CVPR 2027 Dates](https://cvpr.thecvf.com/Conferences/2027/Dates)；[OpenCurious](https://www.opencurious.com/ai-conference-deadlines/cvpr-2027)
- **ICASSP 2027**（加拿大多伦多，2027-05-16 至 21）：全文截稿 **2026-09-23**（早先 PDF 版 CFP 写的是 9/16，后来修订）；2027-01-13 发录用通知，2027-01-27 提交终稿。走 OJSP 通道的需在 9/16 预登记。—— [ICASSP 2027 CFP](https://2027.ieeeicassp.org/call-for-papers/)；[Important dates](https://2027.ieeeicassp.org/eventtype/important-dates/)；[早期 CFP PDF](https://2027.ieeeicassp.org/wp-content/uploads/sites/13/2019/08/ICASSP2027-CallForPapers-May9.pdf)；[OJSP 通道说明](https://signalprocessingsociety.org/publications-resources/ieee-open-journal-signal-processing/information-authors-ojsp/conference-paper-submission-information)
- **IJCAI 2027**（日本京都，2027-08-07 至 13）：摘要 **2027-01-04**，全文 **2027-01-11**，均为 23:59 AoE（官方日期）。—— [IJCAI 2027](https://2027.ijcai.org/)；[WikiCFP](http://www.wikicfp.com/cfp/program?id=1567)
- **AAAI-27**（加拿大蒙特利尔，2027-02-16 至 23）：摘要 2026-07-21，全文 2026-07-28，已截稿。—— [SAI 截稿汇总](https://saiconference.com/blog/ai-conference-deadlines)；[trybibby AI](https://trybibby.com/conference-deadlines/ai)
- **ICCV 2027**（香港，2027 年 10 月初）：官方 CFP 尚未发布；第三方估计 2027-03-05、3/6 或 3/8。—— [trybibby CV](https://trybibby.com/conference-deadlines/cv)；[Uncharted 2027 日历](https://readuncharted.substack.com/p/the-2027-research-conference-calendar)；[OpenCurious](https://www.opencurious.com/ai-conference-deadlines)
- **NeurIPS 2027**：CFP 未发布；估计 2027-05-16 或 05-21 截稿，摘要登记约 5/14。—— [OpenCurious](https://www.opencurious.com/ai-conference-deadlines)；[trybibby](https://trybibby.com/conference-deadlines)

### Inferences
- ECCV 两年一届，2026 届已经开过，下一届是 ECCV 2028，按惯例约 2028 年 3 月截稿（推断，未查）。
- AAAI-28 按 AAAI-27 的周期推断，约 2027 年 7 月下旬至 8 月截稿；ICASSP 2028 约 2027 年 9 月；CVPR 2028 约 2027 年 11 月中旬；ICLR 2028 约 2027 年 9 月下旬至 10 月初（都是推断）。
- 对一个尚未出结果的硕士/博士课题，比较现实的节奏是：先把 RQ1/RQ2 的 dev 证据做完。如果 2027 年 1 月前就有 confirm 级证据，可冲 IJCAI 2027（B）；更稳的是瞄准 ICCV 2027（3 月，A）或 NeurIPS 2027（5 月，A），失败后转投 AAAI-28（A）或 ICASSP 2028（B）；期刊（TNNLS / PR / TCSVT，B）可以随时投。

### Gaps
- ICCV 2027、NeurIPS 2027、AAAI-28、ICLR 2028、ECCV 2028 的官方日期均未发布或未查到。
- ICLR 2027 的截稿日期（应在 2026 年 9–10 月，已过）未核实。

## 问题 3：2023–2026 年同类已录用论文的实验规模、指标和基线（用于校准门槛）

### Takeaway
本细分方向（部件原型 / 可解释滤波器 / 概念定位）的顶会论文通常做到以下程度：**提出或采用定量的部件级指标**（一致性、稳定性、纯度、pointing、IoU），**在带部件标注的数据集上评估**（以 CUB-200 的 15 个部件关键点为主，辅以 Stanford Cars 等只报准确率的数据集），**和多种原型网络基线横向比较**，并报告**均值 ± 标准差**。ICCV 2023 的两个代表工作（Huang et al. 的一致性/稳定性分数、Hesse et al. 的 FunnyBirds）都以"评估方法本身"为贡献；近两年的 arXiv 工作开始用部件标注做定位监督，并关注"监督量多少就够"。

### Cited Findings
- **Huang et al., ICCV 2023**，"Evaluation and Improvement of Interpretability for Self-Explainable Part-Prototype Networks"（pp. 2011–2020）。论文认为此前的原型网络评估以定性或人工判断为主，提出两个分数：**consistency score**（同一原型在不同图像上是否映射到同一个部件）和 **stability score**（输入受轻微扰动后映射是否保持不变）。另提出 SDFA 与 SA 模块改进 ProtoPNet，并发现这两个分数与准确率强正相关。补充材料中给了 IoU 版和 PGD 版的稳定性分数作为稳健性检查。代码：github.com/hqhQAQ/EvalProtoPNet。—— [arXiv 2212.05946](https://arxiv.org/abs/2212.05946v2)；[ICCV 补充材料](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Huang_Evaluation_and_Improvement_ICCV_2023_supplemental.pdf)；[mlanthology](https://mlanthology.org/iccv/2023/huang2023iccv-evaluation)
- **Hesse, Schaub-Meyer, Roth, ICCV 2023**，FunnyBirds（pp. 3981–3991）。这是一个合成数据集，支持"移除单个部件"这类语义干预，用干预结果估计部件重要性的真值，再与解释方法给出的部件重要性比较。评估维度包括 correctness、completeness、contrastivity 以及 coherence，共评测 24 种"模型 × XAI 方法"组合。—— [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2023/html/Hesse_FunnyBirds_A_Synthetic_Vision_Dataset_for_a_Part-Based_Analysis_of_ICCV_2023_paper.html)；[GitHub](https://github.com/visinf/funnybirds)
- **PIP-Net 与原型"纯度"（purity）**：CUB 每张图有 15 个部件点标注，所以纯度只能在 CUB 上计算（Stanford Cars / Dogs / Flowers 没有部件标注）。已报告的数字如 PIP-Net R 准确率 82.0 ± 0.3、纯度 0.63 ± 0.25，PIP-Net C 准确率 84.3 ± 1.0、纯度 0.84 ± 0.11。ProtoQuant 指出原始 PIP-Net 是在另一种 stride 的层上计算这一指标的，**跨论文比较纯度时，协议（层、stride、窗口）不可比**。—— [ProtoQuant arXiv 2602.06592](https://arxiv.org/pdf/2602.06592)；[Personalized Interpretability arXiv 2506.05533](https://arxiv.org/pdf/2506.05533)；[DisParQ arXiv 2610.09802](https://arxiv.org/pdf/2610.09802)；[LucidPPN arXiv 2405.14331](https://arxiv.org/pdf/2405.14331)；[Pixel-Grounded PPN arXiv 2309.14531](https://arxiv.org/pdf/2309.14531)
- **概念瓶颈模型（CBM）的局部性评估**，2024–2026 年 arXiv，收录会议**未在本次检索中核实**：
  - Locality-aware CBM 为每个部件标注点和框，用 Inclusion、mIoU、REP、Deletion 评估 GradCAM。—— [arXiv 2508.14562](https://arxiv.org/pdf/2508.14562)
  - Part-factorized 空间对齐 CBM 用关键点做质心对齐损失，发现只用不到 1% 训练集的对齐监督，就能恢复全监督约四分之三的 pointing 准确率。—— [arXiv 2606.04364](https://arxiv.org/html/2606.04364)
  - 对 CUB 上 CBM 准确率来源的审计发现：只用类别级标签时，局部概念分数会拿"头部"代替身体、翼、尾等概念；实例级监督能稳定改善定位，在更严格的阈值下尤其明显。—— [arXiv 2610.28059](https://arxiv.org/html/2610.28059v1)
  - 另有用部件分割标注检验概念区域可信度的工作。—— [arXiv 2403.14349](https://arxiv.org/html/2403.14349)
  - 也有工作在缺少准确标注时改用 AD / AI / AG 作为替代指标。—— [SL-CBM arXiv 2601.12804](https://arxiv.org/html/2601.12804)
  - DCBM 用 Grad-CAM 加 Grid Pointing Game 评估定位。—— [arXiv 2412.11576](https://arxiv.org/pdf/2412.11576)
- **可解释 CNN 滤波器这条线**（导师参考文献 [3] 的延续）：Zhang et al. 的 Interpretable CNN 不用部件标注，通过滤波器损失让高层滤波器对应部件，用"定位不稳定性"（localization instability）评估；后续有 TPAMI 版本和 2021 年的 Interpretable Compositional CNN。本次检索**没有找到 2024–2025 年 TPAMI 或 CVPR 上直接以"可解释滤波器加部件监督"为主题的新论文**。—— [arXiv 1710.00935](https://arxiv.org/pdf/1710.00935)；[Interpretable CNNs for Object Classification（TPAMI 版）](https://ieeexplore.ieee.org/abstract/document/9050545/)；[Interpretable Compositional CNN arXiv 2107.04474](https://arxiv.org/pdf/2107.04474)
- **Quantus**（Hedström et al., JMLR 24, 2023）：30 多个指标，分为 faithfulness、robustness、localisation、complexity、randomisation、axiomatic 六类，支持 PyTorch。—— [JMLR](https://www.jmlr.org/papers/v24/22-0142.html)

### Inferences
- 门槛校准：ICCV/CVPR 级别的可解释性论文，要么**以新的评估协议为贡献**（Huang 2023、FunnyBirds），要么**以新方法加上对多个强基线的定量胜出为贡献**。只在 RIVAL10 上、只用一个小 backbone 做区域 / 边界 / 边缘三臂比较，更像 B 类（ICASSP / TNNLS / PR）或 A 类期刊的分析型论文。要冲 A 类会议，至少需要：(a) 第二个带部件掩码的数据集（如 PartImageNet、CUB 部件、Pascal-Part，**需另行核实可用性**）；(b) 至少两种 backbone；(c) 与无监督可解释滤波器（Zhang 2018 系）和部件原型网络（ProtoPNet / PIP-Net 系）的横向比较，或说明为什么不可比；(d) 每个配置 ≥3 个种子，报告均值 ± 标准差或置信区间。
- 本课题的"部件缺失时的误响应"和"活跃度匹配的对照滤波器抑制"不是现有原型网络评估的标准项，有可能成为评估层面的差异化贡献，这与 Huang 2023 和 FunnyBirds 那种"以评估为贡献"的路线相呼应。
- CBM 局部性的近期工作（类别级标签会拿头部代替其他部件；少量监督即可恢复大部分定位能力）说明"监督数据量"和"捷径或代理定位"是审稿人会追问的点。本课题可以借鉴，补一条"监督比例曲线"。

### Gaps
- 未逐篇核实 2024–2026 年 CVPR / ICCV / NeurIPS / ICLR / TPAMI 上录用论文的种子数和 backbone 数（Huang 2023 用的 backbone 和数据集清单需要回原文 §4 核对）。
- 未找到 2023–2026 年直接以 RIVAL10 部件掩码做定位监督的已录用论文（这是原创性核查的空白，建议交给 lit-review 技能）。
- 上面 CBM 局部性论文的录用会议均未核实，只能当 arXiv 预印本引用。

## 问题 4：审稿人对可解释性结论期待的评估与统计协议

### Takeaway
可解释性论文的"标配"由四部分组成：
1. **对齐 / 定位类指标**：Network Dissection 的 IoU（经典阈值 0.04，已被批评偏低）、pointing game、IoU 或 mIoU、Inclusion。
2. **忠实性类检查**：deletion / insertion、ROAR / ROAD。
3. **sanity check**：模型参数随机化、标签随机化（Adebayo 2018）。
4. **单元消融的对照设计**：Morcos 2018、Bau 2020 PNAS；Leavitt & Morcos 2021 警告"单元选择性既不充分也非严格必要"，所以单个单元的消融结论必须配对照单元。

统计上应做到：多种子、按图像配对的 bootstrap 或置换检验、多重比较校正、报告置信区间。

### Cited Findings
- **Network Dissection**（Bau et al., CVPR 2017）：单元激活掩码与概念掩码的 **IoU > 0.04** 时，该单元被标为该概念的检测器。原文称定性结论对 IoU 阈值不敏感：阈值改变会影响被标为检测器的单元数，但网络之间的相对排序保持稳定。2023 年的一篇综述批评 0.04 "低得出奇且未加解释"。激活掩码由每个单元的 top-quantile 阈值 T_k 得到。—— [arXiv 1704.05796](https://arxiv.org/pdf/1704.05796)；[arXiv 2312.05337（批评）](https://arxiv.org/pdf/2312.05337)；[CVPR17 oral slides](https://people.csail.mit.edu/bzhou/ppt/presentation_CVPR17_oraltalk.pdf)；[TPAMI 扩展版 arXiv 1711.05611](https://arxiv.org/pdf/1711.05611)
- **Bau et al., PNAS 117(48):30071–30078, 2020**：只移除 20 个单元就可能摧毁网络识别某个类别的能力；反过来只保留这 20 个单元、移除同层另外 492 个，该类准确率基本不变。对最多类别重要的单元，也往往最匹配人类可解释的概念。—— [PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7720226)；[项目页](https://dissect.csail.mit.edu/)；[arXiv 2009.05041](https://arxiv.org/abs/2009.05041v1)
- **Leavitt & Morcos，"Selectivity considered harmful"（ICLR 2021）**：单个单元消融不足以判断选择性是否有用，作者改为直接用正则化调高或调低类别选择性。结论是类别选择性"既不充分也非严格必要，甚至可能损害性能"：降低选择性后，ResNet18 在 Tiny ImageNet 上的测试准确率提高了 2% 以上。正则化并不是把选择性旋转到非单元轴上，而是整体抑制了选择性。—— [arXiv 2003.01262](https://arxiv.org/abs/2003.01262v2)；[ICLR 2021 poster](https://iclr.cc/virtual/2021/poster/2799)
- **ROAR**（Hooker et al., NeurIPS 2019）：按重要性移除 top 比例的特征，**重新训练**后比较准确率下降。Song et al. 2023 指出，信息量更少的归因反而可能在 ROAR 上得分更高；**ROAD**（Rong et al.）用噪声线性插补缓解重训练带来的信息泄漏。—— [arXiv 1806.10758](https://arxiv.org/pdf/1806.10758v3.pdf)；[NeurIPS 2019 元数据](https://papers.nips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Metadata.json)；[Song et al. arXiv 2304.13836](https://arxiv.org/pdf/2304.13836v4)
- **Sanity checks**（Adebayo et al., 2018）：模型参数随机化测试逐层重新初始化，检查解释图是否随之改变；数据随机化测试在打乱标签的数据上重新训练，再比较解释图之间的距离。—— [复现与简化 arXiv 2010.09750](https://arxiv.org/pdf/2010.09750)；[XAI field guide arXiv 2004.14545](https://arxiv.org/pdf/2004.14545)
- 原型网络论文已经开始报告"均值 ± 标准差"的准确率与纯度（如 82.0 ± 0.3 / 0.63 ± 0.25）。—— [Personalized Interpretability arXiv 2506.05533](https://arxiv.org/pdf/2506.05533)

### Inferences（落到本课题的建议协议，供 experiment-protocol 技能参考，**不是已冻结的协议**）
- **定位（RQ1/RQ4）**：每个部件滤波器报告三项：(1) 阈值化后的 IoU，阈值在 val 上按协议固定，并在附录给出阈值扫描曲线（参考 NetDissect 的阈值敏感性论证）；(2) pointing game，即最大响应点落在部件掩码内的比例，并报告 energy-based pointing（掩码内能量占比），避免只看峰值；(3) **边界 F-measure（ODS/OIS 风格）**，只用于边界臂的附加诊断，不能作为主指标，以免主指标偏向某一臂。
- **识别与误响应（RQ1）**：把"部件出现 / 缺失"当作二分类，用滤波器的最大或平均响应做分数，报告 AUROC 和 AUPRC，并在 val 上固定一个工作点后报告缺失样本的误响应率（FPR@固定 TPR）。这一项最能区分"区域对齐但不区分周边结构"的情况，正对应导师原文的问题。
- **RQ2 的关键对照**：`R+E`（通用边缘）必须和 `R+B` 的边缘像素总量、损失权重、调参次数匹配，否则审稿人会说增益来自监督信号的量而不是部件特异性。建议加一个"错配边界"对照（用别的部件或别的图像的边界）作为负控制。
- **抑制诊断（RQ5）**：参考 Bau 2020 的做法，按组移除部件滤波器，并配**活跃度匹配的对照滤波器**（同层、平均激活与激活稀疏度落在同一分位箱）。报告两组的准确率下降之差，重复抽取对照组 ≥100 次得到置换分布，再给出 p 值或置信区间。Leavitt & Morcos 的结论意味着"抑制后掉点少"不能解读为"不可解释"，"掉点多"也不能单独证明"因果依赖"，必须和对照组比较。
- **Sanity check**：在随机初始化网络和标签打乱后的网络上跑同一套定位指标，作为下限，证明指标不是由图像边缘结构"白送"的（这对边界和边缘监督尤其重要）。
- **统计**：每臂 ≥3 个种子（confirm 级建议 5 个）。主比较按**同一测试图像配对**，做配对 bootstrap（例如 10k 次重采样，种子与图像两层分层重采样）得到差值的 95% 置信区间。多部件、多指标比较用 Holm 或 Benjamini–Hochberg 校正，并事先指定 1–2 个主指标（AGENTS.md 也要求先冻结）。按部件大小分箱（RQ4）时报告每箱的样本数，避免小样本分箱得出伪显著结论。
- 忠实性指标（deletion/insertion、ROAR）对本课题是次要的：本课题评估的是滤波器的选择性，不是事后归因图，但审稿人可能要求至少做一种，用来说明滤波器响应确实被分类器使用。

### Gaps
- Network Dissection 原文的 top-quantile 数值（记忆中为 0.5%，即每单元前 0.005 分位）**本次检索未证实**，需要回原文 §2 核对。
- Morcos et al. 2018（"On the importance of single directions for generalization"）与 Zhou et al. 2018（"Revisiting the importance of individual units in CNNs via ablation"）的具体结论本次检索**未返回原始来源**，只能凭背景知识，不能引用。凭记忆：Morcos 发现泛化好的网络对单方向消融更不敏感、类别选择性不能预测单元重要性；Zhou 发现消融单个单元对整体准确率影响小，但对个别类别影响大。需要核实。
- Adebayo 2018 原文（arXiv 1810.03292）、pointing game 原文（Zhang et al. 2016/2018 "Top-down neural attention by excitation backprop"）、energy-based pointing（Score-CAM, Wang et al. CVPRW 2020）本次没有直接检索到原始页面。
- 没有找到专门针对"可解释性指标的多种子统计检验规范"的权威指南，上面的统计建议属于一般实践推断。

## 问题 5：审稿人对"监督式可解释性"论文的典型质疑及预防

### Takeaway
本次检索没有直接拿到 OpenReview 上的相关审稿意见，以下多为基于已检索文献的推断。最可能出现的质疑有六类：(1) "这只是多任务分割或边缘检测"；(2) 监督信号的量和类型没有匹配（尤其是 RQ2）；(3) 标注成本与可扩展性；(4) 单数据集、小 backbone、结论不能泛化；(5) 指标偏向某一臂或存在泄漏；(6) 单元抑制结论被过度解读。强论文的做法是事先设计对照、负控制和"监督量曲线"来预先回应。

### Cited Findings
- 近期工作关注"只需少量部件监督"：用不到 1% 训练集的关键点对齐，就能恢复全监督约四分之三的 pointing 准确率。这说明"标注成本"在审稿中是一个被量化回答的问题。—— [arXiv 2606.04364](https://arxiv.org/html/2606.04364)
- 只用类别级监督时，模型会用头部等代理区域来"定位"其他部件；实例级监督能改善定位，而且在严格阈值下改善更明显。由此可见，审稿人会关注定位是不是捷径，以及指标阈值是否过宽。—— [arXiv 2610.28059](https://arxiv.org/html/2610.28059v1)
- 不少竞争方法明确把"不用部件标注"当作卖点：Zhang et al. 的可解释 CNN 不用额外标注，另有 CBM 工作强调不用概念定位标注就能提升可信度。审稿人很可能拿它们来质疑"为什么要用标注"。—— [arXiv 1710.00935](https://arxiv.org/pdf/1710.00935)；[arXiv 2403.14349](https://arxiv.org/html/2403.14349)
- 跨论文的定位或纯度数字因层、stride、窗口不同而不可比。—— [ProtoQuant arXiv 2602.06592](https://arxiv.org/pdf/2602.06592)
- 单元选择性与网络功能之间的关系有争议，提高选择性甚至可能损害准确率。—— [arXiv 2003.01262](https://arxiv.org/abs/2003.01262v2)
- ROAR 类重训练评估存在信息泄漏问题。—— [arXiv 2304.13836](https://arxiv.org/pdf/2304.13836v4)

### Inferences（预防策略）
- **"只是多任务分割"**：说清楚贡献不是分割精度，而是**单个滤波器的选择性**（部件存在 / 缺失的判别、对周边结构的误响应）。要和"共享 backbone 加独立分割头"的多任务基线对比：如果多任务头的分割很好但滤波器本身不选择，正好凸显本方法的意义。同时报告分类准确率的代价（RQ5），表明"可解释"不以性能为代价，或者如实给出代价。
- **"增益来自更多监督而非部件边界"**：`R+E` 与 `R+B` 匹配边缘像素量和损失权重，加上错配边界的负控制，并做同样次数的调参（AGENTS.md 已有此硬规则）。这是 RQ2 的核心，也是最有力的预防。
- **标注成本**：边界由现有区域掩码自动导出，不需要额外标注，要明确写出来。可以补一条"区域掩码比例 × 边界监督"的曲线（如 10% / 25% / 100%）。
- **泛化**：除 RIVAL10 外至少再做一个带部件掩码的数据集，至少两个 backbone（例如 ResNet-18/50 加一个 VGG 类，以便与 Zhang 2018 系对齐）。如果时间不够，就在论文里把它明确列为局限，目标换成 B 类或期刊。
- **指标泄漏 / 偏向**：主指标在 val 上冻结。边界 F-measure 不作为主指标（会偏向 `R+B`），主指标用对三臂中立的 pointing / IoU / AUROC。sanity check 用随机网络和打乱标签作为下限，说明边缘响应不是平凡地来自图像梯度。
- **单元抑制被过度解读**：只做组级抑制，配活跃度匹配的对照和置换分布；结论措辞限定为"分类对这组滤波器的依赖程度相对于对照"，不写"因果解释"。
- **定位 SP 叙事**：导师组的 matched-filtering 视角（参考文献 [2]）可以把"边界监督使滤波器更接近部件几何的匹配滤波器"作为理论动机，这是投 ICASSP、TNNLS 或 TIP 时区别于纯 CV 论文的卖点（推断）。

### Gaps
- 没有拿到 OpenReview 上 ProtoPNet、CBM、可解释 CNN 类论文的真实审稿意见（本会话只能 WebSearch，无法抓取 OpenReview 页面），上面的质疑清单是推断，不是引述。
- 没有核实 PartImageNet、Pascal-Part、CUB 部件分割等第二数据集与本课题部件（耳、喙、轮）的对应关系和许可。
