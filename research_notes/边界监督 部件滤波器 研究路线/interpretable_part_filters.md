# Interpretable / part-selective CNN filters and concept/part-supervised representations (2017–2026): nearest prior work for "boundary supervision of part filters"

> Compiled 2026-11-28 for the RIVAL10 boundary-supervision project (RESEARCH_ANCHOR RQ1–RQ5).
>
> **Verification legend (read this first):**
> - **[S]** = existence, venue, authors, code URL or claim confirmed this session from a search-result abstract or snippet (WebSearch). The full PDF was **not** read.
> - **[M]** = from the researcher's prior knowledge of the paper, **not re-fetched this session**. Every loss written as [M] must be checked against the PDF before it is adopted or cited in the thesis.
> - **[U]** = unverified, or could not be found.
>
> **Access limitation:** WebFetch to `arxiv.org` and `api.crossref.org` failed: the hosts are outside this cloud session's allowed network. So **no paper full text was read** and no DOI was resolved. All equations below are therefore [M] unless stated otherwise. If verbatim checks are needed, `arxiv.org` and `api.crossref.org` (plus `openaccess.thecvf.com` and `openreview.net`) must be allowed in the session network settings.
>
> **Search scope (for the originality question):** WebSearch (general web index, standard and extended modes). The queries combined: "part boundary supervision interpretable filters", "prototype boundary-aware contour loss interpretability", "explanation supervision boundary contour right for the right reasons", "part segmentation boundary loss part-based classifier interpretability", "boundary-aware attention supervision CAM loss interpretability", "concept supervision part edges filters selectivity part boundaries RIVAL10/PartImageNet/Pascal-Part", "spatially aware concept bottleneck segmentation supervision", and RIVAL10 + concept filters. Dates covered: 2017 to Nov 2026. Google Scholar, CVF open access and OpenReview were **not** queried directly; only their pages surfacing in the web index were seen.

---

## Q1. The Interpretable-CNN family (Zhang et al.) and the Network-Dissection family (Bau et al.): objectives, metrics, critiques

### Takeaway
ICNN-style methods make high-layer filters part-like **without part labels**, using a template/mutual-information loss plus a spatial mask. Dissection-style methods **measure** filter–concept alignment post hoc, using thresholded-activation IoU against segmentation masks (later CLIP- or language-based variants drop the masks). Neither family uses part **boundaries** as a training signal. Both define "part" as a blob, a ball-like template or an IoU region, which leaves the separation between a part and its surround unaddressed. That separation is exactly the gap named in the project title.

### Cited Findings

**ICNN: Zhang, Wu, Zhu, "Interpretable Convolutional Neural Networks", CVPR 2018** [S venue/existence: [CVF PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_Interpretable_Convolutional_Neural_CVPR_2018_paper.pdf), [arXiv 1710.00935](https://arxiv.org/pdf/1710.00935)]
- [S] A filter loss pushes each filter in a high conv layer toward a single object part. It needs no part annotations, and the classification loss is left unchanged. A mask layer estimates the part location during training and filters out noisy activations — [arXiv 1901.02413 snippet](https://arxiv.org/pdf/1901.02413v1); [CVPR PDF](http://www.stat.ucla.edu/~sczhu/papers/Conf_2018/CVPR_2018_Interpretable_CNN.pdf)
- [S] Experiments used Pascal VOC Part, among other datasets — [arXiv 1710.00935](https://arxiv.org/pdf/1710.00935)
- [M] Objective. Feature map $x\in\mathbb{R}^{n\times n}$ of filter $f$. Template set $\mathbf T=\{T^-,T_{\mu_1},\dots,T_{\mu_{n^2}}\}$:
  $T_\mu(i,j)=\tau\max\!\big(1-\beta\,\tfrac{\|(i,j)-\mu\|_1}{n},-1\big)$ and $T^-(i,j)=-\tau$, with $\tau=0.5/n^2$, $\beta=4$. Prior: $p(T_\mu)=\alpha/n^2$, $p(T^-)=1-\alpha$.
  Filter loss: $\mathcal L_f=-MI(\mathbf X;\mathbf T)=-\sum_T p(T)\sum_x p(x|T)\log\frac{p(x|T)}{p(x)}$, where $p(x|T)=\exp(\mathrm{tr}(x\cdot T))/Z_T$.
  It decomposes as $-H(\mathbf T)+H(\mathbf T'\!=\!\{T^-,\mathbf T^+\}|\mathbf X)+\sum_x p(\mathbf T^+,x)H(\mathbf T^+|X\!=\!x)$: low inter-category entropy (fire on one category, stay silent on others) plus low spatial entropy (one peak).
  Mask layer: $\hat\mu=\arg\max_{\mu}x_{\mu}$, $x^{\text{masked}}=\max(x\circ T_{\hat\mu},0)$.
  Total: $\mathcal L=\mathcal L_{\text{cls}}+\lambda\sum_f\mathcal L_f$.
  **Relevance:** the negative template $T^-$ is an explicit "part absent → silence" term. This is the closest prior to the project's "false response when the part is absent" metric.
- [M] Evaluation:
  - Part interpretability: Network-Dissection IoU on annotated parts.
  - **Location instability**: for each filter, the std over images of the normalised distance between the inferred peak and annotated landmarks.
  - Classification accuracy cost relative to the original network.
  - Datasets: ILSVRC-2013 DET Animal-Part, CUB-200-2011, Pascal-VOC-Part.
  - Official code (MatConvNet) at `github.com/zqs1022/interpretableCNN` [M: repo name from memory, not re-checked].
- [S] Follow-up journal version: "Interpretable CNNs for Object Classification", IEEE TPAMI, DOI 10.1109/TPAMI.2020.2982882 — [IEEE Xplore 9050545](https://ieeexplore.ieee.org/abstract/document/9050545/); [doi](https://doi.org/10.1109/tpami.2020.2982882). [S] In its ablation, filters trained with both the filter loss and the mask layer had much lower localisation instability than filters trained with the mask layer alone — [arXiv 1901.02413](https://arxiv.org/pdf/1901.02413)
- [S] Interpretable Compositional CNNs: Shen, Wei, …, Zhang, IJCAI 2021, pp. 2971–2978, DOI 10.24963/ijcai.2021/409. Filters are split into groups, and a loss makes each group fire consistently on the same part or region. It uses no part or region annotations. The authors say the original ICNN "only represents parts in ball-like areas". Official PyTorch code: [github.com/ada-shen/icCNN](https://github.com/ada-shen/icCNN), with datasets CelebA, CUB, PASCAL-Part and Helen — [IJCAI](https://ijcai.org/proceedings/2021/409); [arXiv 2107.04474](https://arxiv.org/pdf/2107.04474)
- [S existence] Explanatory Graph ("Interpreting CNN Knowledge via an Explanatory Graph", [arXiv 1708.01785](https://arxiv.org/pdf/1708.01785); AAAI 2018 [M]) and "Interpreting CNNs via Decision Trees" ([ar5iv 1802.00121](https://ar5iv.labs.arxiv.org/html/1802.00121); CVPR 2019 [M]). [M] Both are post hoc: they mine part patterns from filter peaks (graph nodes) or build decision trees over ICNN filter contributions. Neither adds supervision.

**Network Dissection: Bau, Zhou, Khosla, Oliva, Torralba, CVPR 2017** [S existence: [arXiv 1704.05796](https://arxiv.org/pdf/1704.05796)]
- [M] Metric:
  - Unit activation $A_k(x)$ is upsampled to $S_k(x)$.
  - A dataset-level threshold $T_k$ is set so that $P(a_k>T_k)=0.005$ (top 0.5% quantile).
  - Binary mask: $M_k(x)=[S_k(x)\ge T_k]$.
  - $IoU_{k,c}=\frac{\sum_x|M_k(x)\cap L_c(x)|}{\sum_x|M_k(x)\cup L_c(x)|}$. Unit $k$ is a "detector" for concept $c$ if $IoU_{k,c}>0.04$.
  - The Broden dataset unions concept masks for colour, texture, material, part, object and scene.
  - Reported finding: rotating the representation basis reduces the number of detectors, which is used to argue that units are axis-aligned.
- [S] Net2Vec (Fong & Vedaldi, CVPR 2018) quantifies how concepts are encoded by **combinations** of filters, by learning concept segmentations and scoring filter–concept overlap with IoU — [arXiv 1801.03454](https://arxiv.org/pdf/1801.03454). [M] It learns weights $w\in\mathbb R^K$ with $M(x;w)=\sigma(\sum_k w_k A_k(x)+b)$ and trains them with a class-balanced per-pixel loss, $\mathcal L=-\frac1N\sum[\alpha\,M L+(1-\alpha)(1-M)(1-L)]$, $\alpha=1-\overline{L}$. This is **structurally the same class balancing as HED**. Reported findings: concepts are distributed over many filters, and single filters are polysemantic.
- [M] Compositional Explanations of Neurons (Mu & Andreas, NeurIPS 2020): beam search over logical forms $F$ (AND/OR/NOT of Broden concept masks) maximising $IoU(M_k,F)$. Reported finding: many units are polysemantic or detect spurious compositions.
- [M] MILAN (Hernandez et al., ICLR 2022): picks the description $d$ maximising pointwise mutual information with the unit's exemplar set $E$, $\arg\max_d \log p(d|E)-\log p(d)$. Annotations: MILANNOTATIONS.
- [S] CLIP-Dissect (Oikarinen & Weng; ICLR 2023 [M]) uses CLIP image–text similarity to label neurons without masks, and was benchmarked against MILAN and NetDissect — [arXiv 2204.10965](https://arxiv.org/html/2204.10965v5); [OpenReview PDF](https://openreview.net/pdf/a302e0072a6e15c8c0361c022bb9d3518f1a7127.pdf). [M] Uses soft-WPMI between unit activations and concept–image CLIP similarities.
- [S] FALCON (Kalibhat et al.; CVPR 2023 [M]) matches CLIP embeddings of cropped high-activation regions against captions (LAION-400m), with a cosine threshold γ > 0.8. A later paper notes that FALCON explains only a small fraction of neurons — [summary in search results](https://arxiv.org/html/2603.24953v1)
- [S] INVERT (Bykov, Kopf, Nakajima, Kloft, Höhne), "Labeling Neural Representations with Inverse Recognition", **NeurIPS 2023** (not 2024). It labels a unit with the compositional concept the unit best detects, gives a statistical-significance measure, and does not need segmentation masks. Code: [github.com/lapalap/invert](https://github.com/lapalap/invert) — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4e52bbb99690d1e05c7ef7b4c8b3569a-Abstract.html). [M] Its alignment metric is the AUROC of the unit's (pooled) activation for separating concept-positive from concept-negative images. This matches the project's "recognition" metric (AUROC of part presence from the filter response).
- [S] Gonzalez-Garcia, Modolo, Ferrari, "Do Semantic Parts Emerge in CNNs?" (IJCV 2018 [M]) used Pascal-Part boxes and found that most filters do not respond systematically to any semantic part — [PDF](https://calvin-vision.net/wp-content/uploads/Publications/gonzalez17ijcv.pdf)
- [S] Critique of neuron-description evaluation: Describe-and-Dissect reports that labelling every neuron "depictions" beats all methods on MILANNOTATIONS, and that method rankings flip with the similarity metric used — [arXiv 2403.13771](https://arxiv.org/html/2403.13771v1). CoSy proposes an evaluation of textual neuron explanations — [arXiv 2405.20331](https://arxiv.org/pdf/2405.20331)

### Inferences
- The ICNN negative template and the INVERT/AUROC framing give ready-made precedents for two of the project's primary metrics: absent-part silence and presence AUROC. Network-Dissection IoU (with its top-0.5% quantile threshold) is the de facto localisation metric. Because it scores **area overlap** only, it rewards blob-like responses and is insensitive to whether a response stops at the part's edge. This motivates adding a boundary-sensitive localisation metric, such as Boundary-F or Boundary IoU (see Q4).
- The ICNN line explicitly constrains part **shape** (ball-like templates), and icCNN relaxes this to groups and regions. No member of the family uses annotated part geometry, either regions or contours.

### Gaps
- Exact ICNN hyper-parameters ($\alpha$, $\lambda$) and the official repository name need checking against the PDF and GitHub (fetch blocked).
- Not checked: ICNN's reported accuracy drop, or whether later Zhang-group papers (e.g., 2023–2025 interaction-based interpretability) touch part edges.

---

## Q2. Concept-, part- and region-supervised models: objectives, evaluation, code. Which use boundary or contour supervision?

### Takeaway
Supervised concept and part models supervise **presence** (CBM, CW), **regions or boxes** (part-segmentation classifiers, GAIN, RRR/GradMask, Energy loss, CAM guidance), or **nothing spatial** (ProtoPNet family, PIP-Net, PDiscoNet, CompositionalNets). None of the methods found uses part **contours or boundaries** as a target for the representation. The closest boundary-aware item, RES (NeurIPS 2022), treats annotation boundaries as **uncertain** and down-weights them, rather than using them as a training signal.

### Cited Findings

**Concept-presence supervision**
- [M] Concept Bottleneck Models (Koh et al., ICML 2020): $\hat c=g(x)$, $\hat y=f(\hat c)$. Joint objective: $\mathcal L=\mathcal L_Y(f(g(x)),y)+\lambda\sum_j\mathcal L_{C_j}(g_j(x),c_j)$, with independent, sequential and joint training variants. Evaluated on CUB (112 attributes) and OAI; supports test-time intervention. Code: `github.com/yewsiang/ConceptBottleneck` [M].
- [M] Concept Whitening (Chen, Bei, Rudin, Nature Machine Intelligence 2020): replaces BatchNorm with whitening $\psi(Z)=W(Z-\mu)$, $W^\top W=\Sigma^{-1}$, followed by an orthogonal rotation $Q$. It optimises $\max_{Q^\top Q=I}\sum_{j}\frac{1}{n_j}\sum_{x\in X_{c_j}} q_j^\top\psi(Z(x))$ (spatially pooled activation) on the Stiefel manifold via a Cayley transform, alternating with task training. Evaluated with concept purity (AUC) and the inter-concept correlation of axes. Code: `github.com/zhiCHEN96/ConceptWhitening` [M]. **No spatial target**: concepts come from Places/COCO images.
- [S] Spatial / local CBM variants (2024–2026, mostly arXiv; venues unverified):
  - SALF-CBM: spatial concept maps from CLIP local embeddings, no human labels — [arXiv 2502.20134](https://arxiv.org/pdf/2502.20134v1)
  - Locality-aware CBM: prototypes tie concepts to regions — [arXiv 2508.14562](https://arxiv.org/html/2508.14562v1)
  - SL-CBM: enforces locality faithfulness via concept-level saliency — [arXiv 2601.12804](https://arxiv.org/pdf/2601.12804)
  - DCBM: concept proposals from segmentation/detection foundation models — [arXiv 2412.11576](https://arxiv.org/pdf/2412.11576)
  - PF-CBM: part-factorised, on DINOv3, with **bounding-box** supervision or a PCA foreground target — [arXiv 2606.04364](https://arxiv.org/html/2606.04364)
  - None uses masks or contours as a direct concept-map target.

**Part-prototype family (unsupervised parts, spatially implicit)**
- [M] ProtoPNet (Chen et al., NeurIPS 2019):
  - Similarity: $g_{p_j}(z)=\max_{\tilde z\in\text{patches}(z)}\log\frac{\|\tilde z-p_j\|^2+1}{\|\tilde z-p_j\|^2+\epsilon}$.
  - Loss: $\mathrm{CE}+\lambda_1\mathrm{Clst}+\lambda_2\mathrm{Sep}$.
  - $\mathrm{Clst}=\frac1n\sum_i\min_{j:p_j\in P_{y_i}}\min_{\tilde z}\|\tilde z-p_j\|^2$ and $\mathrm{Sep}=-\frac1n\sum_i\min_{j:p_j\notin P_{y_i}}\min_{\tilde z}\|\tilde z-p_j\|^2$.
  - Training also includes a prototype projection step and a last-layer L1 term.
  - Code: `github.com/cfchen-duke/ProtoPNet` [M]. [S] The standard recipe of CE + cluster + separation losses is described in later work — [arXiv 2301.04011](https://arxiv.org/pdf/2301.04011)
- [M] TesNet (Wang et al., ICCV 2021): each class has an orthonormal basis-concept subspace on the Grassmann manifold. It adds an orthonormality loss $\sum_c\|B_c^\top B_c-I\|_F^2$ and a subspace-separation loss (maximise projection distance between class subspaces).
- [M] ProtoPool (Rymarczyk et al., ECCV 2022): prototypes are shared across classes via a Gumbel-softmax slot assignment, with "focal similarity" (max minus mean similarity).
- [M] Deformable ProtoPNet (Donnelly, Barnett, Chen, CVPR 2022): prototypes are made of spatially deformable sub-parts.
- [M] PIP-Net (Nauta et al., CVPR 2023): self-supervised alignment $\mathcal L_A=-\frac{1}{HW}\sum\log(\mathbf z'_{hw}\cdot\mathbf z''_{hw})$ between two augmentations; tanh-loss $\mathcal L_T=-\frac1D\sum_d\log(\tanh(\sum_b p_{b,d})+\epsilon)$ to avoid collapse; sparse non-negative scoring layer. Code: `github.com/M-Nauta/PIPNet` [M].
- [S] Pixel-grounded ProtoPartNN (Carmichael et al., WACV 2024): earlier ProtoPartNNs "localize to the entire image, contrary to generated explanatory visualizations". It adds receptive-field constraints — [CVF PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Carmichael_Pixel-Grounded_Prototypical_Part_Networks_WACV_2024_paper.pdf)
- [S] Support/trivial prototypes (ICCV 2023) add a closeness loss toward the **decision** boundary. That is a classifier-space boundary, not an image edge — [CVF PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_Learning_Support_and_Trivial_Prototypes_for_Interpretable_Image_Classification_ICCV_2023_paper.pdf)
- [S] ProtoSeg (WACV 2023): segmentation prototypes with a Jeffrey's-divergence diversity loss. Some prototypes fall on boundary regions, but there is **no boundary loss** — [CVF PDF](https://openaccess.thecvf.com/content/WACV2023/papers/Sacha_ProtoSeg_Interpretable_Semantic_Segmentation_With_Prototypical_Parts_WACV_2023_paper.pdf)
- [S] PDiscoNet (van der Klis et al., ICCV 2023): part discovery from image labels only. Loss terms: concentration, orthogonality, equivariance, presence, classification; part-dropout. Better part discovery on CUB, CelebA and PartImageNet with no classification penalty. Code: [github.com/robertdvdk/part_detection](https://github.com/robertdvdk/part_detection) — [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/van_der_Klis_PDiscoNet_Semantically_consistent_part_discovery_for_fine-grained_recognition_ICCV_2023_paper.html). [M] Concentration term $\mathcal L_{conc}=\sum_k\mathrm{Var}_{(i,j)\sim a_k}[(i,j)]$, i.e., the spatial variance of part map $a_k$. [S] PDiscoFormer (2024) replaces the concentration prior with a total-variation loss — [arXiv 2407.04538](https://arxiv.org/pdf/2407.04538v2). **Note:** a TV loss penalises map gradients everywhere. It is the closest "edge-related" regulariser in part discovery, but it is unsupervised and works against sharp, boundary-aligned edges rather than for them.
- [M] CompositionalNets (Kortylewski et al., CVPR 2020): a generative von Mises–Fisher mixture over L2-normalised features, $p(f_p|\mathcal A_y)=\sum_k\alpha_{p,k,y}\,\mathrm{vMF}(f_p|\lambda_k)$, with an outlier model for occlusion. Evaluated on occluded PASCAL3D+ / MS-COCO. Code: `github.com/AdamKortylewski/CompositionalNets` [M].

**Part-segmentation-supervised classifiers**
- [S] Sitawarin et al., "Part-Based Models Improve Adversarial Robustness", ICLR 2023. A part-segmentation network is followed by a tiny classifier, trained end-to-end to segment and then classify. Evaluated on PartImageNet, Cityscapes and PASCAL-Part. Higher clean accuracy and robustness than a ResNet-50 baseline, with up to +15 pp clean accuracy at a fixed robustness level. Code: [github.com/chawins/adv-part-model](https://github.com/chawins/adv-part-model) — [arXiv 2209.09117](https://arxiv.org/abs/2209.09117v2); [ICLR poster](https://www.iclr.cc/virtual/2023/poster/11504). [M] Loss: $\mathcal L=(1-c_{seg})\,\mathrm{CE}_{cls}+c_{seg}\,\mathrm{CE}_{seg}(\text{part masks})$. The metric is classification and robustness, **not** filter interpretability.
- [S] Hingun & Wagner (Berkeley tech report 2023) scale part models with part **bounding boxes** instead of masks — [EECS-2023-153](https://digitalassets.lib.berkeley.edu/techreports/ucb/incoming/EECS-2023-153.pdf)
- [M] PartImageNet (He et al., ECCV 2022): 158 ImageNet classes with part masks. [S] Mentioned as providing part and object annotations — [Compositor PDF](https://www.cs.jhu.edu/~alanlab/Pubs23/he2023compositor.pdf)
- [M] Attribute Prototype Network (Xu et al., NeurIPS 2020): attribute-prototype maps regularised for compactness, evaluated for attribute **localisation** on CUB part landmarks. Spatial supervision is not used.

**Explanation / attention region supervision ("right for the right reasons")**
- [S] RRR (Ross, Hughes, Doshi-Velez, IJCAI 2017) adds a regulariser that suppresses input-gradient values on features annotated as irrelevant — [survey, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13499446/); [Explanation-Guided Learning survey, arXiv 2212.03954](https://arxiv.org/html/2212.03954.pdf). [M] Objective: $\mathcal L=\sum_n\mathrm{CE}_n+\lambda_1\sum_n\sum_d\big(A_{nd}\,\partial_{x_{nd}}\sum_k\log\hat y_{nk}\big)^2+\lambda_2\|\theta\|^2$, where $A$ is the irrelevance mask.
- [M] GradMask (Simpson et al., 2019): the same idea with a saliency-gradient penalty outside the mask. Right for the Right Concept (Stammer et al., CVPR 2021) and XIL / Schramowski et al. (Nat. Mach. Intell. 2020) apply Grad-CAM-based penalties.
- [M] GAIN (Li et al., CVPR 2018): $\mathcal L=\mathcal L_{cls}+\alpha\mathcal L_{am}+\omega\mathcal L_e$. Attention mining $\mathcal L_{am}=\frac1n\sum_c s^c(I^{*c})$, the score on the image with its attention erased. External supervision $\mathcal L_e=\frac1n\sum_c(A^c-H^c)^2$ against pixel masks $H^c$.
- [M] Rao et al., "Studying How to Efficiently and Effectively Guide Models with Explanations" (ICCV 2023): compares L1, per-pixel and RRR losses with the **Energy loss** $\mathcal L_{loc}=-\frac{\sum_{p\in B}\Phi^+_p}{\sum_p\Phi^+_p}$ (fraction of positive attribution inside the box). Uses VOC/COCO boxes and reports Energy as the best trade-off.
- [S] Saliency Learning (Ghaeini et al.) trains with ground-truth explanation annotations — [arXiv 1902.08649](https://arxiv.org/pdf/1902.08649)
- [S] **RES** (Gao et al., NeurIPS 2022 [M venue]) is explicitly designed for "inaccuracy of the human explanation annotation boundary" and "incompleteness of the annotation region" — [arXiv 2206.13413](https://arxiv.org/pdf/2206.13413). It treats boundaries as noise, not as a signal.
- [S] CAM attention guidance with BCE against focus-region masks for fracture classification — [arXiv 2203.10690](https://arxiv.org/pdf/2203.10690). An anatomy-guided method (2026) compares aggregate in/out-of-mask attention rather than enforcing pixel-wise alignment, specifically to be robust to imprecise mask boundaries — [arXiv 2607.10851](https://arxiv.org/html/2607.10851)
- [S] Biomedical explanation supervision (2026) finds heterogeneous effects that depend on the loss form and coefficient. Stronger supervision made saliency more selective, with lower annotation coverage — [arXiv 2605.10054](https://arxiv.org/html/2605.10054)

**Dataset**
- [S] RIVAL10 (Moayeri et al., CVPR 2022): about 26k instances, 10 classes, object masks and **18 attribute masks**; the masks are intended for interpretability and saliency scoring — [arXiv 2201.10766](https://arxiv.org/html/2201.10766). No RIVAL10 + concept-filter or part-filter training paper was found.

### Inferences
- The spatial supervision available in prior work falls on three levels: presence (CBM/CW), region or box (GAIN, RRR/GradMask, Energy, part-seg classifiers, PF-CBM), and none (prototypes, discovery). "Boundary as target" is an unoccupied level. The **Energy loss** and **GAIN's $\mathcal L_e$** are the most natural region-loss baselines to compare with or reuse for arm `R`.
- RES and the anatomy-guided work argue that mask boundaries are **unreliable**, so they relax supervision there. This is a direct counter-hypothesis to RQ1, and it is relevant to RQ4 (boundary quality). The thesis should cite it as the main reason boundary supervision might **hurt**.
- Sitawarin et al. show that part-mask supervision can raise accuracy and robustness. This is useful for RQ5 (downstream cost/benefit), though their model is a segmenter plus classifier, not part-selective filters inside a classifier.

### Gaps
- Exact loss weights and forms (GAIN ω, Sitawarin $c_{seg}$, PDiscoNet terms, PIP-Net) are unverified (fetch blocked).
- Whether VLG-CBM or other 2025–2026 CBMs use mask (not box) supervision was not checked.
- Attribute-localisation papers using CUB landmarks were not individually verified.

---

## Q3. Filter-level disentanglement and selectivity; matched-filter, Gabor and other structured priors

### Takeaway
Class-level filter selectivity is trained directly by CSG (ECCV 2020, code available). Part-level selectivity is trained by ICNN and icCNN. The Mandic/Stankovic group frames convolution as matched filtering, which gives a signal-processing reading of "part filter = matched template". However, the **specific "existing concept-filter model"** and the 2026 SPM lecture note could not be located. Independent literature warns that selectivity is a poor proxy for causal importance. This supports the project's matched-activity control filters in the suppression diagnostic.

### Cited Findings
- [S] CSG (Liang et al., "Training Interpretable CNNs by Differentiating Class-specific Filters", ECCV 2020, LNCS pp. 622–638). Filter–class entanglement is reduced by a learnable **sparse Class-Specific Gate** after the last conv layer, trained with classification loss plus a gate-sparsity term. Gains reported for localisation and adversarial-sample detection; experiments include VOC Part. Code: [github.com/hyliang96/CSGCNN](https://github.com/hyliang96/CSGCNN) — [arXiv 2007.08194](https://arxiv.org/abs/2007.08194); [ECVA](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3891_ECCV_2020_paper.php). [M] Form: gate $G\in[0,1]^{C\times K}$. The CSG path multiplies features by $G_{y}$, and $\mathcal L=\mathrm{CE}(f(x),y)+\lambda_1\mathrm{CE}(f(x\odot G_y),y)+\lambda_2\|G\|_1$.
- [S] Matched-filter view: Stankovic & Mandic, "Convolutional Neural Networks Demystified: A Matched Filtering Perspective Based Tutorial" ([arXiv 2108.11663](https://arxiv.org/pdf/2108.11663)). The search result does **not** confirm the TSMC 53(6) venue given in the anchor; the anchor's citation is treated as supplied by the supervisor and is [U] for this session. Also Li, Zhao, Stankovic, Mandic, "Demystifying CNNs for Images by Matched Filters" ([arXiv 2210.08521](https://arxiv.org/abs/2210.08521)): the convolution–activation–pooling chain is matched filtering, which "clarifies the physical meaning of learned parameters". A 2025 paper casts causal CNNs as FIR filters and cites this line — [arXiv 2510.24125](https://arxiv.org/html/2510.24125v1)
- [U] **Xing, Li, Zhao, Davies, Stankovic, Mandic 2026, SPM 43(4), DOI 10.1109/MSP.2026.3674060**: searches for the title and the DOI returned no matching record, and Crossref could not be reached. Existence is not disproven; it is likely too recent to be indexed. The "concept-filter model" it presumably describes remains unidentified (anchor §5 Q1).
- [M] Structured or parametric filter priors that could underpin a "domain-knowledge" model: Gabor CNNs (Luan et al., IEEE TIP 2018), SincNet (Ravanelli & Bengio 2018), steerable / harmonic filters. None targets object parts.
- [M] Orthogonality and sparsity constraints: Orthogonal CNNs (Wang et al., CVPR 2020), $\|W^\top W-I\|$ penalties, and group-sparse or L1 gating as in CSG. These decorrelate filters but supply no semantic target.
- [M] Selectivity vs importance: Morcos et al., "On the importance of single directions for generalization" (ICLR 2018), found that class selectivity of units is a poor predictor of their ablation importance. Leavitt & Morcos, "Selectivity considered harmful" (ICLR 2021), found that regularising **against** class selectivity barely hurts, and can help, accuracy. Zhou et al. 2018 ("Revisiting the importance of individual units") and Bau et al. 2020 (PNAS, "Understanding the role of individual units") ablate units and measure class-specific drops. Hooker et al., ROAR (NeurIPS 2019), argue that removal-based evaluation needs controls for distribution shift.

### Inferences
- For RQ5, the matched-activity control-filter ablation in the anchor directly answers the Morcos/Leavitt critique, because selectivity and activity level are confounded. The thesis should cite these works when motivating that control. ROAR-style distribution shift means zeroing vs mean-replacement of filters should be specified in the frozen protocol.
- A matched-filter reading suggests a concrete mathematical hypothesis for boundary supervision. A filter trained only on regions can act as a low-pass "blob" template, matching texture inside the part. Adding a boundary target pushes it toward a template with band-pass/edge structure at the part's outline, which should reduce responses to similar texture outside the part. This is an inference, not something found in the literature.

### Gaps
- The concept-filter base model and the 2026 SPM lecture note: not found. The supervisor must supply the code or preprint.
- The CSG loss form needs verification against the PDF and repo.

---

## Q4. Has anyone combined part-region supervision with explicit part-boundary/edge supervision **for interpretability**? Closest hits

### Takeaway
**No paper was found that supervises interpretable filters, concepts or prototypes with part regions plus part boundaries, or that uses a generic-edge control.** The scope was web-index search only, see the header. Boundary and edge supervision is widespread, but only for **segmentation or saliency accuracy**: HED, CASENet, Gated-SCNN, Boundary loss, Contour loss, and boundary-aware weakly supervised segmentation. Within interpretability, boundaries appear only as a nuisance to be relaxed (RES, anatomy-guided attention) or as unsupervised smoothness (PDiscoFormer's TV). The gap claim is therefore plausible, but it is **not yet a verified originality claim**: Google Scholar, CVF and OpenReview were not queried directly.

### Cited Findings
**Closest hits (ranked by proximity)**
1. [S] RES: explanation supervision that explicitly models **annotation-boundary inaccuracy** — [arXiv 2206.13413](https://arxiv.org/pdf/2206.13413). Its boundary is a noise region, not a target.
2. [S] Anatomy-guided attention regularisation (2026) is deliberately insensitive to mask boundaries — [arXiv 2607.10851](https://arxiv.org/html/2607.10851)
3. [S] PDiscoFormer: a TV regulariser on part maps, which is edge-related but unsupervised — [arXiv 2407.04538](https://arxiv.org/pdf/2407.04538v2)
4. [S] Sitawarin et al.: part-region (mask) supervision for classification, with no boundary term — [arXiv 2209.09117](https://arxiv.org/abs/2209.09117v2)
5. [S] Net2Vec: a class-balanced per-pixel concept loss (HED-like weighting) used for **probing**, not training the network — [arXiv 1801.03454](https://arxiv.org/pdf/1801.03454)
6. [S] Contour Loss (2019): salient-object segmentation with pixels near the border weighted more heavily. Segmentation, not interpretability — [arXiv 1908.01975](https://arxiv.org/pdf/1908.01975)
7. [S] Sfumato supervision measures loss near the contour to reveal small contour errors (instance segmentation, noisy labels) — [arXiv 2406.10891](https://arxiv.org/html/2406.10891). Boundary-aware portrait segmentation uses a boundary attention loss as intermediate supervision — [arXiv 1901.03814](https://arxiv.org/pdf/1901.03814)
8. [S] A 2026 prototype-network study in surgical vision found that prototype models trade boundary precision for spatially traceable evidence and underperform on boundary-sensitive segmentation — [MDPI J. Imaging](https://www.mdpi.com/2313-433X/12/8/374). This is evidence that interpretable prototype maps are boundary-poor.

**Boundary losses and metrics usable by arms R+B and R+E** [all M, segmentation literature]
- HED (Xie & Tu, ICCV 2015): $\ell=-\beta\sum_{j\in Y_+}\log\Pr(y_j=1)-(1-\beta)\sum_{j\in Y_-}\log\Pr(y_j=0)$, with $\beta=|Y_-|/|Y|$, plus deep side-output supervision and fusion.
- CASENet (Yu et al., CVPR 2017): category-aware semantic edges with multi-label class-balanced BCE.
- Gated-SCNN (Takikawa et al., ICCV 2019): a dual-task shape stream with edge BCE and a dual-task consistency loss.
- Boundary loss (Kervadec et al., MIDL 2019 / MedIA 2021): $\mathcal L_B=\int_\Omega\phi_G(q)\,s_\theta(q)\,dq$, with $\phi_G$ the signed distance to the GT boundary.
- Metrics: Boundary-F / BF-score (Csurka et al., BMVC 2013) and Boundary IoU (Cheng et al., CVPR 2021). These would add a boundary-sensitive localisation metric alongside Dissection IoU.
- [M] Boundary-aware weakly supervised segmentation: AffinityNet (Ahn & Kwak, CVPR 2018) and BES (Chen et al., ECCV 2020) refine CAMs with learned or inferred boundaries. The goal is pseudo-mask quality, not the interpretability of filters.

### Inferences
- The defensible novelty is narrow and specific. It is: (a) supervising **individual, pre-assigned part filters** inside a classifier with part-boundary targets derived from region masks; (b) evaluating with interpretability metrics (localisation, presence AUROC, absent-part false responses, suppression vs matched-activity controls) rather than segmentation mIoU; (c) a **generic image-edge control** with matched pixel budget. No hit combines (a)+(b), and none uses (c).
- Because segmentation boundary losses are mature, the thesis should not claim a new loss. The contribution is the **controlled question** (RQ1–RQ4) together with a boundary-sensitive interpretability evaluation.

### Gaps
- Not searched directly: Google Scholar ("boundary" + "concept whitening" / "ProtoPNet" / "interpretable CNN"), CVF open-access full-text search, OpenReview 2024–2026, or IEEE TNNLS/TIP. A `lit-review` pass with fetch access should check these before any originality statement is written into the thesis.
- The "semantic part boundary detection" literature (part-level semantic edges) was not checked. It could contain part-edge datasets or targets usable for RQ4 boundary quality.

---

## Q5. Known critiques: leakage, locality failures, saliency sanity checks, dissection pitfalls

### Takeaway
Concept models leak non-concept information and often do not use the right image regions. Saliency maps can be insensitive to the model. Dissection IoU depends on arbitrary thresholds and vocabularies. Unit selectivity does not imply importance. Each critique maps onto a control in the anchor's design: the absent-part false-response test, the generic-edge arm, thresholds frozen on val, and matched-activity suppression controls.

### Cited Findings
- [S] Mahinpei et al., "Promises and Pitfalls of Black-Box Concept Learning Models": concept representations encode more than the intended concepts (leakage), and task-blind training and concept whitening do not fully prevent it — [arXiv 2106.13314](https://arxiv.org/pdf/2106.13314)
- [S] Margeloiu et al., "Do Concept Bottleneck Models Learn as Intended?": post hoc saliency shows CBM concepts often do not correspond to anything semantically meaningful in input space — [arXiv 2105.04289](https://arxiv.org/pdf/2105.04289)
- [S] Raman, Espinosa Zarlenga, Heo, Jamnik, "Do Concept Bottleneck Models Respect Localities?" (v1 titled "…Obey Locality?"): concept predictors often fail to respect localities and may use spuriously correlated features; concept correlations can yield accurate yet non-local models — [arXiv 2401.01259](https://arxiv.org/abs/2401.01259). A NeurIPS 2023 page exists — [neurips.cc/virtual/2023/75210](https://neurips.cc/virtual/2023/75210) [U: probably a workshop entry; main-conference status not verified].
- [S] Leakage follow-ups: an information-theoretic leakage measure, with concept embedding models found to leak substantially — [arXiv 2504.14094](https://arxiv.org/html/2504.14094v2); an argument that leakage is not always harmful (2026) — [arXiv 2606.10669](https://arxiv.org/html/2606.10669) [abstract only].
- [S] Prototype critiques: Pixel-grounded ProtoPartNN finds that prototype localisation covers the whole image — [WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Carmichael_Pixel-Grounded_Prototypical_Part_Networks_WACV_2024_paper.pdf). A human-centric study finds that "not all part-prototype methods are equal" for interpretability — [Sci. Rep. 2023](https://www.nature.com/articles/s41598-023-49854-z). Consistency and stability evaluation for part-prototype networks — [arXiv 2212.05946](https://arxiv.org/pdf/2212.05946)
- [M] Saliency sanity checks (Adebayo et al., NeurIPS 2018): parameter-randomisation and label-randomisation tests show several attribution maps behave like edge detectors, independent of the model. **This matters directly here.** If a generic-edge-supervised arm (R+E) "looks" better in gradient maps, that may be edge-detector behaviour, not part selectivity. Evaluation should therefore use the filter responses themselves, not input-gradient saliency. Related: Kindermans et al. 2019 (unreliability of saliency); Hooker et al. 2019 (ROAR).
- [S] Neuron-labelling evaluation pitfalls (MILANNOTATIONS baseline, metric-dependent rankings) — [arXiv 2403.13771](https://arxiv.org/html/2403.13771v1). [M] Network Dissection pitfalls: the fixed top-0.5% quantile and the 0.04 IoU cut-off are arbitrary; dataset-level IoU favours large concepts; results depend on the Broden vocabulary and its mask quality. Net2Vec and Compositional Explanations show concepts are distributed and units polysemantic, so a single-unit IoU understates or misattributes encoding.
- [S] Gonzalez-Garcia et al.: most filters are not semantic-part detectors on Pascal-Part — [PDF](https://calvin-vision.net/wp-content/uploads/Publications/gonzalez17ijcv.pdf)

### Inferences
- Several critiques map onto design choices already in the anchor:
  - Locality and leakage (Raman, Margeloiu) → the absent-part false-response metric.
  - Sanity checks (Adebayo) → the R+E edge control, plus evaluating the filter maps themselves rather than gradient saliency.
  - Selectivity ≠ importance (Morcos, Leavitt) → suppression against matched-activity controls.
  - Dissection threshold arbitrariness → thresholds frozen on val.
  The thesis can present these as a principled response to the literature.
- Dissection IoU favours large concepts, and RIVAL10 parts vary greatly in size (the anchor notes small parts vanish at 14×14). The localisation metric should be reported per size bin (RQ4), and a boundary metric with a tolerance band should be added.

### Gaps
- Not verified: Adebayo/Kindermans/Hooker details; the exact venue of Raman et al. (workshop vs main track); and whether any locality benchmark (e.g., Raman's synthetic datasets) has been run on RIVAL10.
