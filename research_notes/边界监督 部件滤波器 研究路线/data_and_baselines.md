# Data and Baselines: RIVAL10, alternative part datasets, the "existing concept-filter model", pseudo-masks, reviewer-expected baselines

Research date: 2026-11-28. Network notes for this session: arxiv.org, openaccess.thecvf.com, api.semanticscholar.org, aip.riken.jp and the GitHub API were **blocked** (DNS/proxy refusal), so primary PDFs could not be opened. raw.githubusercontent.com **was** reachable, so the official RIVAL10 code and JSON files were read directly (saved copies: `/tmp/claude-0/-home-user-final-project/3f76a4df-fd38-53c0-9f54-f5e07ab601d0/scratchpad/rival/`). Anything taken only from search-engine snippets is marked "(snippet)"; anything from prior model knowledge that could not be re-verified is kept in the Gaps sections and marked "UNVERIFIED".

## Q1. RIVAL10: classes, size, splits, attributes, masks, collection, download, license, issues

### Takeaway
RIVAL10 = ~26k ImageNet images in 10 CIFAR-10-style classes (2 ImageNet synsets each), with 18 binary attributes per image and a segmentation mask for every positive attribute instance plus the entire object; 11 of the 18 attributes are localized (part-like) and 7 are global. Masks are stored as base64-encoded images inside per-image pickles and are resized to 224x224 and binarized by the official loader; there is no official validation split, the license forbids redistribution, and the release folders also contain synthetic "superimposed/removed" attribute-edited images that must be excluded from clean experiments.

### Cited Findings
**Classes (exact, from official `datasets/label_mappings.json`, 20 entries)** — [label_mappings.json](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/label_mappings.json)
- 0 truck = moving van + semi; 1 car = waggon (station wagon) + convertible; 2 plane = airliner + military plane; 3 ship = ocean liner + container vessel; 4 cat = Persian cat + Egyptian cat; 5 dog = Labrador retriever + golden retriever; 6 equine = sorrel + zebra; 7 deer = gazelle + impala (*Aepyceros melampus*); 8 frog = tailed frog (*Ascaphus trui*) + tree frog; 9 bird = goldfinch (*Carduelis carduelis*) + house finch (*Carpodacus mexicanus*).
- "RIVAL10 adopts CIFAR10 classes via Imagenet... two Imagenet synsets are combined for each RIVAL10 class"; "26k Images over 10 classes, 18 Visual Attributes Per Image, Attribute and Object Segmentations" — [RIVAL10 project page (official index.html)](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/index.html) / [mmoayeri.github.io/RIVAL10](https://mmoayeri.github.io/RIVAL10/index.html)
- Attributes are chosen so that "any two classes can be distinguished by at least one attribute (informative)" and "a human classifying RIVAL10 images may appeal to these attributes (intuitive)"; "segmentation masks for every positive attribute instance" — [project page](https://mmoayeri.github.io/RIVAL10/index.html)

**The 18 attributes (exact order = index in label vector)** — [local_rival10.py `_ALL_ATTRS`](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/local_rival10.py)
- `['long-snout','wings','wheels','text','horns','floppy-ears','ears','colored-eyes','tail','mane','beak','hairy','metallic','rectangular','wet','long','tall','patterned']`
- The authors' own attribute-ablation script iterates over only the first 11: `['long-snout','wings','wheels','text','horns','floppy-ears','ears','colored-eyes','tail','mane','beak']` (these are the localized ones; ablation greys out the mask region) — [attr_importance.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/attr_importance.py)

**Mask format / resolution / loader behaviour** — [local_rival10.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/local_rival10.py)
- Per image `X.JPEG` the release contains `X_attr_labels.npy` (row 0 = 18-d binary present vector, row 1 = "changed_attrs": attributes that were removed or pasted, i.e. not natural), `X_merged_mask.JPEG` (union of all attribute masks), and `X_attr_dict.pkl` (dict attr-name -> base64 image URI; key `'entire-object'` holds the object mask).
- `save_uri_as_img` decodes the base64 PNG, resizes to 224x224 (`PIL.resize`, default filter), sums channels and sets every nonzero pixel to 1 (hard binarization after resampling).
- Directory layout `{root}/{train|test}/{ordinary|superimposed|removed}/`; `include_aug=False` by default keeps only `ordinary`. "superimposed"/"removed" are attribute-edited synthetic instances.
- Training transform: shared RandomResizedCrop(scale 0.8–1.0, ratio 0.75–1.25) + horizontal flip applied identically to image and masks; images then resized to 224x224 (aspect ratio not preserved).
- `__getitem__` wraps the pickle load in a bare `try/except` returning an empty dict, i.e. images whose mask pickle fails to load silently get **no masks** (all-zero attr_masks).
- The non-local `RIVAL10` class uses `train_test_split_by_url.json` and has commented-out code printing "Missing {} entire object masks. Fix that.", i.e. some images lack entire-object masks — [rival10.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/rival10.py)

**Splits**
- Official split is train/test only (loader flag `train=True/False`); no validation split in code — [local_rival10.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/local_rival10.py)
- Size of split: about 21k train / 5k test (snippet, secondary source; exact counts not confirmed) — [search snippet via ResearchGate/arXiv listing](https://www.researchgate.net/publication/358142798_A_Comprehensive_Study_of_Image_Classification_Model_Sensitivity_to_Foregrounds_Backgrounds_and_Visual_Attributes)

**How masks were collected (snippet from the paper; PDF not opened)**
- Two-phase annotation: workers first labelled the 18 attributes, then drew a segmentation for each positive attribute instance; a second qualification test scored workers by IoU of their masks against ground-truth masks. Every sample has a class label and complete binary labels for all 18 attributes — [arXiv 2201.10766 (snippet)](https://arxiv.org/abs/2201.10766); [CVPR 2022 PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Moayeri_A_Comprehensive_Study_of_Image_Classification_Model_Sensitivity_to_Foregrounds_CVPR_2022_paper.pdf)
- Crowdsourcing platform name: not shown in the snippets (see Gaps).

**Download / code / license**
- Dataset zip: `curl -L 'https://app.box.com/index.php?rm=box_download_shared_file&shared_name=iflviwl5rbdgtur1rru3t8f7v2vp0gww&file_id=f_944375052992' -o rival10.zip`; fine-tuned linear heads: shared_name `cvrqihbz6u0y9niyf5f4eazkhzki7lgr`, file_id `f_944516981880` — [README](https://github.com/mmoayeri/RIVAL10)
- Official repo is `github.com/mmoayeri/RIVAL10` (branch `gh-pages`, 39 commits, 4 stars, 2 open issues at time of fetch) — [GitHub](https://github.com/mmoayeri/RIVAL10)
- License "UMD Software RIVAL10 Dataset, Copyright (C) 2022 University of Maryland": single-copy download for university/non-profit/research users; any purpose except commercial benefit; recipient will not copy, sell, or give to any third party — [README license](https://github.com/mmoayeri/RIVAL10)

**Known issues found in the official repo**
- README says "Most plots are generated in noise_analysis.py" but that file does not exist — [GitHub](https://github.com/mmoayeri/RIVAL10)
- `_DATA_ROOT = None` must be edited by hand; `merge_all_masks` initialises `merged_mask` with zeros so its `None` check is dead code (harmless) — [local_rival10.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/datasets/local_rival10.py)
- Silent empty-mask fallback on pickle failure (above).

**Per-attribute frequency**
- The project page shows a figure of "attribute frequencies across classes", but the numbers are only in an image, not text — [project page](https://mmoayeri.github.io/RIVAL10/index.html)

### Inferences
- Localized vs global (from the authors' ablation list): **localized/part-like (11)** = long-snout, wings, wheels, text, horns, floppy-ears, ears, colored-eyes, tail, mane, beak; **global (7)** = hairy, metallic, rectangular, wet, long, tall, patterned. Of the localized ones, `text` is not an object part (it is a printed region on trucks/planes/ships), and `colored-eyes` is very small; the brief's example parts (ears, beaks, wheels) are all in the localized set.
- `ears` vs `floppy-ears` are separate attributes: for dogs the two may be mutually exclusive or overlapping per image; this must be checked in the data before treating them as distinct part filters (cannot verify without download).
- Boundary-quality risk: masks are hand-drawn (canvas → base64), resampled to 224x224, then binarized with "any nonzero → 1", which slightly dilates masks; boundary targets extracted from these will be at best ~1–2 px accurate at 224 and should be computed from the native-resolution decoded mask (before the loader's resize) if possible. This supports RQ4's "boundary quality" axis.
- Leakage risk: images come from ILSVRC2012 (loader paths point to an ImageNet copy and synset IDs). If they are drawn from the ImageNet *train* set, any ImageNet-pretrained backbone has seen the RIVAL10 test images. Use the same init for all arms (fair across arms), but report this and consider a from-scratch or self-supervised-init sanity arm.
- Because there is no official val split, a fixed stratified val split carved from train (by class and by attribute presence) must be frozen in the protocol before training.
- Exclude `superimposed`/`removed` instances (keep `include_aug=False`) and drop/flag images whose `changed_attrs` row is nonzero.

### Gaps
- Exact train/test image counts and exact per-attribute counts/areas: not verified (paper PDF blocked; need to compute after download — cheap and should be done in a data audit script).
- Annotation platform (MTurk or other), number of annotators per image, and inter-annotator agreement: not verified.
- Native resolution of stored masks (before 224 resize): unknown until download.
- Content of the 2 open GitHub issues: GitHub API blocked.
- Whether RIVAL10 images come from ImageNet train or val: UNVERIFIED (inferred from code paths only).

## Q2. Papers that used RIVAL10 (2022–2026) and reported localisation baselines

### Takeaway
RIVAL10 is used mainly for (a) foreground/background sensitivity and spurious-feature analysis (original paper), (b) concept-annotated evaluation of concept/vision-language methods, and (c) recently, concept-localization evaluation of concept bottleneck models (SL-CBM, 2026, IoU/Dice against RIVAL10 masks). No paper was found that trains part-selective CNN filters with RIVAL10 masks or with boundary supervision.

### Cited Findings
- Original paper uses noise and saliency analyses with object masks to measure background vs foreground sensitivity and to discover spurious features; attribute ablation greys out attribute regions — [project page](https://mmoayeri.github.io/RIVAL10/index.html); [attr_importance.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/attr_importance.py)
- Text-To-Concept (and Back) via Cross-Model Alignment (Moayeri et al., 2023): uses RIVAL10 as a 10-class problem; attribute labels used to verify zero-shot concept vectors, not as spatial supervision (snippet) — [arXiv 2305.06386](https://arxiv.org/pdf/2305.06386)
- SL-CBM: Enhancing Concept Bottleneck Models with Semantic Locality (arXiv 2601.12804, Jan 2026): evaluates concept saliency maps on RIVAL-10 against segmentation masks with IoU, Dice and C-IoU, evaluating only ground-truth-present concepts (snippet) — [arXiv 2601.12804](https://arxiv.org/html/2601.12804)
- A concept-bottleneck paper describes RIVAL10 as "a concept-annotated variant of CIFAR-10, comprising 26000 images, 18 concepts, and 10 object classes" (snippet; appears to be Uncertainty-aware CBM) — [arXiv 2510.00773](https://arxiv.org/html/2510.00773v1)
- "Corner Cases" (TMLR 08/2025) discusses localized concepts in CBMs making reliance on spurious features inspectable; dataset use not confirmed (snippet) — [arXiv 2505.03569](https://arxiv.org/pdf/2505.03569)
- Hard ImageNet (Moayeri et al., NeurIPS 2022 D&B) is a sister dataset from the same group with object segmentations for classes with strong spurious cues — [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/4120362f930b0b683cd30b71af56fad1-Paper-Datasets_and_Benchmarks.pdf)
- DOT-CBM (CVPR 2025) targets CBMs that mislocalize local concepts using part-attribute masks, but the snippet refers to a CIFAR-10-based dataset, not confirmed to be RIVAL10 — [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Xie_Discovering_Fine-Grained_Visual-Concept_Relations_by_Disentangled_Optimal_Transport_Concept_Bottleneck_CVPR_2025_paper.pdf)

### Inferences
- SL-CBM's IoU/Dice/C-IoU on RIVAL10 is the closest published "attribute localisation on RIVAL10" protocol; adopting compatible metrics (plus present-only and absent-image false-response metrics) makes results comparable and pre-empts reviewers.
- The gap "part-boundary supervision of CNN filters on RIVAL10" appears open, but this is only as strong as the searches here (no Scholar "cited by" access).

### Gaps
- Full "cited by" list could not be retrieved (Semantic Scholar API, Google Scholar, arXiv blocked). Numbers reported by SL-CBM/DOT-CBM on RIVAL10 were not read.
- Should be re-run in an environment with arXiv/Scholar access: query "RIVAL10" in full text 2023–2026.

## Q3. What is the "existing concept-filter model" from the supervisor's group?

### Takeaway
No publicly findable paper, preprint or code release named a "concept-filter model" from Mandic/Stankovic/Xing/Davies. The group's public line is the matched-filter interpretation of CNNs (2021–2024 tutorials; complex-valued extension), and the cited 2026 SPM lecture note itself could not be found online (DOI/title searches returned nothing). The model must be obtained from the supervisor; treat it as **UNKNOWN** until then.

### Cited Findings
- Stankovic & Mandic, "Convolutional Neural Networks Demystified: A Matched Filtering Perspective Based Tutorial" (arXiv 2108.11663; TSMC 2023): convolution acts as a matched filter that tests the input for predefined features — [arXiv 2108.11663](https://arxiv.org/abs/2108.11663)
- Li, Zhao, Stankovic, Mandic, "Demystifying CNNs for Images by Matched Filters" (arXiv 2210.08521): interprets the convolution–activation–pooling chain via matched filtering; one-layer MNIST examples where templates are class averages (snippet) — [arXiv 2210.08521](https://arxiv.org/abs/2210.08521)
- Wang, Li, Babic, Deng, Stankovic, Mandic, "Widely Linear Matched Filter: A Lynchpin towards the Interpretability of Complex-valued CNNs" (arXiv 2401.16729) — [arXiv 2401.16729](https://arxiv.org/abs/2401.16729)
- Mandic talk "Interpretable Convolutional NNs and Graph CNNs: Role of Domain Knowledge" (RIKEN AIP seminar; WI-IAT 2024 keynote) makes the matched-filter interpretability argument; no RIVAL10 or part supervision mentioned (snippet) — [RIKEN AIP event](https://aip.riken.jp/events/event_172546/); [WI-IAT 2024 keynotes](https://www.wi-iat.com/wi-iat2024/projects-KeynoteSpeakers.html)
- Searches for the exact DOI 10.1109/MSP.2026.3674060 and title "Demystifying CNNs: The Role of Domain Knowledge in Enhancing Interpretability and Efficiency" returned no matching record — [search, 2026-11-28](https://www.mdpi.com/2076-3417/14/24/11612) (irrelevant top hit, shown only to document the null result)
- Closest public "filter = part/concept" models outside the group: Zhang, Wu, Zhu ICNN (CVPR 2018), in which each high-layer filter is assigned one object part during training without part labels; and Interpretable Compositional CNNs (arXiv 2107.04474), which group filters so each group responds to one part/region — [ICNN arXiv 1710.00935](https://arxiv.org/abs/1710.00935); [ICCNN arXiv 2107.04474](https://arxiv.org/html/2107.04474)

### Inferences
- The likeliest meanings of "existing concept-filter model": (a) a group-internal (possibly unpublished, or in the SPM lecture note) CNN where selected late-layer channels are tied to RIVAL10 concepts by spatial (region) supervision, i.e. exactly the `R` arm; or (b) an ICNN-style template-loss model reinterpreted as matched filters. Both are guesses.
- Practical consequence: the project should ask the supervisor for the model/code now, and meanwhile define a self-contained `R` baseline (ResNet-18 backbone, K designated concept channels at a chosen layer, per-channel mask BCE/Dice loss on resized part masks + classification CE) so work is not blocked; swap in the supervisor's model when received.

### Gaps
- The 2026 SPM lecture note (ref [1]) could not be retrieved; its content (and whether it defines the concept-filter model) is unverified. IEEE Xplore and Imperial Spiral were not reachable/indexed via search.
- No code release found for any Mandic-group interpretable-CNN work (GitHub search not possible).

## Q4. Alternative / secondary part-annotated datasets

### Takeaway
PartImageNet (158 ImageNet classes, ~24k images, 11 superclasses, part masks) is the best secondary dataset: ImageNet-domain like RIVAL10, overlapping categories (quadrupeds, birds, cars, aeroplanes, boats), dense part masks. PartImageNet++ scales this to all 1k classes (100k images, ~3.3k part categories) but has a license ambiguity. PASCAL-Part / Panoptic-Parts and PACO are other options; CUB-200-2011 has only keypoints.

### Cited Findings
- PartImageNet (He et al., ECCV 2022): 158 ImageNet classes, ~24,000 (24,080) images, grouped into 11 super-categories following WordNet; images "conform to licensing for research purposes" (no formal license name found) — [arXiv 2112.00933](https://arxiv.org/pdf/2112.00933); [ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136680124.pdf)
- PartImageNet fully supervised baseline: DeepLab v3+ ≈ 60.57 mIoU on PartImageNet val (snippet from WPS-SAM) — [WPS-SAM arXiv 2407.10131](https://arxiv.org/pdf/2407.10131)
- PartImageNet++ (Li et al., ECCV 2024): all 1,000 ImageNet-1K classes, 100K images with part annotations, 406,364 part masks; part categories 3,310 (paper) vs 3,308 (HF card); license CC BY-NC-SA 4.0 in paper vs MIT tag on Hugging Face (conflict) — [arXiv 2407.10918](https://arxiv.org/html/2407.10918v1); [HF dataset](https://huggingface.co/datasets/lixiao20/PartImageNetPP); [ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09027.pdf)
- PASCAL-Part: part annotations for 20 PASCAL VOC classes; Pascal-Part-116 is a common open-vocabulary split (snippets) — [PartImageNet arXiv](https://arxiv.org/pdf/2112.00933); [LangHOPS arXiv 2510.25263](https://arxiv.org/pdf/2510.25263)
- PACO: Parts and Attributes of Common Objects — [arXiv 2301.01795](https://arxiv.org/pdf/2301.01795)
- Hard ImageNet (object masks, not parts) and Salient ImageNet (core/spurious feature masks) from the Feizi group are spurious-feature resources, not part datasets — [Hard ImageNet](https://proceedings.neurips.cc/paper_files/paper/2022/file/4120362f930b0b683cd30b71af56fad1-Paper-Datasets_and_Benchmarks.pdf); [Sahil Singla page](https://singlasahil14.github.io/)

### Inferences
- Cross-dataset validation plan: map RIVAL10 parts to PartImageNet parts where semantics match (e.g. Quadruped head/tail, Bird head/wings/tail, Car tires≈wheels, Aeroplane wings). PartImageNet parts are coarser (head, body, leg, tail…) than RIVAL10's (ears, beak, snout), so only some RIVAL10 parts transfer; "ears"/"beak" have no direct PartImageNet counterpart (head contains them).
- Overlap warning: PartImageNet and RIVAL10 both draw from ImageNet; image-level overlap (same ImageNet file) is possible and must be deduplicated by file ID before any "cross-dataset" claim.
- PartImageNet++'s NC license conflict must be resolved from the official GitHub before use.

### Gaps (UNVERIFIED leads from prior knowledge; confirm before citing)
- UNVERIFIED: PartImageNet part list (e.g. Quadruped: head, body, foot, tail; Bird: head, body, wing, foot, tail; Car: body, tier, side mirror; Aeroplane: head, body, engine, wing, tail; Boat: body, sail), official repo `github.com/TACJu/PartImageNet`, COCO-format polygon annotations.
- UNVERIFIED: PASCAL-Part (Chen et al., CVPR 2014) ~10k images, ~190 fine part classes, often merged; Cityscapes-/PASCAL-Panoptic-Parts (Meletis et al., CVPR 2021) with toolkit `github.com/pmeletis/panoptic_parts`.
- UNVERIFIED: PACO ~75 object categories, ~456 object-part categories, ~641k part masks on LVIS/Ego4D images.
- UNVERIFIED: CUB-200-2011: 11,788 images, 200 classes, 15 part keypoints (no part masks); PDiscoNet (ICCV 2023) is unsupervised part discovery evaluated with CUB keypoints, not a mask release. ADE20K has object-part annotations in an object-part hierarchy. Spawrious is a synthetic spurious-correlation benchmark without part masks (not suitable).

## Q5. Pseudo-mask tools to scale annotations; reliability for parts

### Takeaway
Foundation segmenters (SAM family, Grounded-SAM, DINO features) are used as teachers in weakly supervised part segmentation, but no direct published evaluation of SAM/SAM 2/SAM 3 zero-shot part masks on PartImageNet or PASCAL-Part was found here. Pseudo-masks should therefore be treated as a separate "boundary quality" condition (RQ4), validated against RIVAL10 human masks, not mixed into the main comparison.

### Cited Findings
- WPS-SAM (arXiv 2407.10131) builds weakly supervised part segmentation on foundation models (SAM) and evaluates on PartImageNet and PASCAL-Part (snippet; SAM-specific numbers not read) — [arXiv 2407.10131](https://arxiv.org/pdf/2407.10131)
- LangHOPS (arXiv 2510.25263) reports open-vocabulary part segmentation on PartImageNet and Pascal-Part-116 with hIoU (harmonic mean of seen/unseen mIoU) — [arXiv 2510.25263](https://arxiv.org/pdf/2510.25263)
- PartSeg (few-shot part segmentation via part-aware prompt learning) — [arXiv 2308.12757](https://arxiv.org/pdf/2308.12757)

### Inferences
- Since RIVAL10 already supplies human masks for every positive localized attribute, pseudo-masks are not needed for the main experiment; their best use is (i) a controlled low-quality-boundary condition and (ii) annotating a secondary dataset.
- A cheap reliability check: run a promptable segmenter with RIVAL10 part names (or box prompts from the human mask) and report IoU/boundary-F vs human masks per attribute; parts like ears/beak/eyes are expected to be weaker than wheels (inference, not measured).

### Gaps
- No primary evaluation numbers found for SAM / SAM 2 / SAM 3 / Grounded-SAM / DINOv2–v3 part co-segmentation on part benchmarks (search returned only adjacent work). Needs follow-up with arXiv access.

## Q6. Baselines a reviewer would expect; official code; RIVAL10 compatibility

### Takeaway
The minimum credible set is: (1) plain classifier + Network Dissection-style unit-vs-part IoU; (2) the `R` region-supervised concept-filter model; (3) ICNN (unsupervised part filters, ref [3]); (4) a CBM / spatially-localized CBM (SL-CBM already reports RIVAL10 localisation); (5) a multitask segmentation-head control (same masks, supervised through a separate head instead of the filters); plus `R+E` edge control as required by the brief. Attention-supervision (GAIN/RRR) and prototype models (ProtoPNet/PIP-Net) are "nice-to-have" comparators.

### Cited Findings
- ICNN: each high-layer filter represents one object part, learned without part labels; evaluated with part-interpretability (IoU) and location-stability metrics — [arXiv 1710.00935](https://arxiv.org/abs/1710.00935); [CVPR 2018 PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_Interpretable_Convolutional_Neural_CVPR_2018_paper.pdf); extended "Interpretable CNNs for Object Classification" — [arXiv 1901.02413](https://arxiv.org/pdf/1901.02413)
- Interpretable Compositional CNNs: filter groups forced to the same part/region, different groups to different parts — [arXiv 2107.04474](https://arxiv.org/html/2107.04474)
- SL-CBM: CBM with semantic locality, evaluated on RIVAL-10 masks with IoU/Dice/C-IoU — [arXiv 2601.12804](https://arxiv.org/html/2601.12804)
- RIVAL10 repo provides fine-tuned linear heads for several pretrained models and attribute-ablation code (grey-fill attribute region, measure accuracy drop) usable as the RQ5 suppression diagnostic reference — [GitHub README](https://github.com/mmoayeri/RIVAL10); [attr_importance.py](https://raw.githubusercontent.com/mmoayeri/RIVAL10/gh-pages/attr_importance.py)

### Inferences
- Priority for this project (cost-ordered): `cls` + NetDissect-style IoU (cheap, same backbone) → `R` → `R+B` / `R+E` → multitask-head control → ICNN → SL-CBM/CBM. ProtoPNet/PIP-Net and GAIN/RRR are optional, since they answer a different question (prototype or saliency alignment, not filter selectivity).
- Compatibility: all baselines can consume RIVAL10 via the official `LocalRIVAL10` loader (224x224 masks, 18-d labels). ICNN's original release is MatConvNet; a PyTorch re-implementation would be needed (UNVERIFIED, see below).
- Cutout/occlusion augmentation is a cheap control for "any spatial regularisation helps" and is easy to match in budget.

### Gaps (UNVERIFIED official code URLs from prior knowledge; confirm before citing)
- ICNN: `github.com/zqs1022/interpretableCNN` (MatConvNet/MATLAB).
- Network Dissection: `github.com/CSAILVision/NetDissect-Lite` (PyTorch).
- ProtoPNet: `github.com/cfchen-duke/ProtoPNet`; PIP-Net: `github.com/M-Nauta/PIPNet`.
- CBM: `github.com/yewsiang/ConceptBottleneck`.
- RRR (Right for the Right Reasons): `github.com/dtak/rrr`; GAIN: no official code known (only third-party re-implementations).
- None of these was checked for RIVAL10 support; none is known to ship a RIVAL10 loader.
