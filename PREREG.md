# PREREG.md · 预注册（状态：FROZEN · prereg-v1）

> 在 Phase 1 第一次正式训练前定稿 → `git tag prereg-v1` → 上传 OSF 取时间戳。tag 之后 hook 会拦截修改，本文件只能追加（追加需要 ADR）。
> 论文中的"事先预测"只引用 tag 对应 commit 的本文件。

## 1. 元信息
- 版本：prereg-v1（git tag `prereg-v1`；由智能体按用户授权定稿，ADR-013）
- 数据切分：`splits/rival10_v1.json`，sha256 = `db8e02781343b5b4a1403f0f4dc012654d6f1af1f9bd799b0b814728d4a201a8`
- eval 版本：eval-v1.0，即 git tag `eval-v1.0` 指向的 commit（与本文件同一 commit）
- 分析代码 commit：git tag `prereg-v1` 指向的 commit
- OSF 链接：待你上传（需要你的账户）；时间戳以 git tag 的 commit 时间为准，OSF 作为第二份外部存证

## 2. 纳入的部件（G0 已签，ADR-013）
calib 缺席数 n_p = 同类缺席数（同类 = train 流行率 ≥ 5% 的类别，见 `results/audit/prevalence.csv`）。

| 部件 | 局部 mask | 中位 s_p（stride 16） | calib 同类缺席 n_p | 中位 q_p | 纳入 | 理由 |
|---|---|---|---|---|---|---|
| long-snout | 是 | 1.80 | 126 | 0.870 | ✅ | 达标 |
| wings | 是 | 2.98 | 43 | 0.897 | ✅ | 达标 |
| wheels | 是 | 2.57 | 102 | 0.868 | ✅ | 达标 |
| text | 是 | 1.53 | 391 | 0.790 | ✅ | 达标 |
| horns | 是 | 1.89 | 45 | 0.798 | ✅ | 达标 |
| ears | 是 | 1.85 | 56 | 0.833 | ✅ | 达标 |
| colored-eyes | 是 | 1.32 | 377 | 0.803 | ✅ | 达标 |
| tail | 是 | 1.73 | 632 | 0.838 | ✅ | 达标 |
| mane | 是 | 2.25 | 52 | 0.860 | ✅ | 达标 |
| floppy-ears | 是 | 2.67 | 12 | 0.878 | 单列 | n_p < 19；只在 α = 0.1 下报告 |
| beak | 是 | 0.83 | 10 | 0.754 | 单列 | s_p < 1 且 n_p < 19 |

纳入规则（事先写死）：局部 mask（排除 7 个整物体属性）；calib 中缺席图 ≥ 19；stride 16 下中位 s_p ≥ 1。

## 3. 主指标（三个，冻结）
1. Surround Leakage（g = r = 16 px），↓
2. 部件识别 AP（宏平均），↑
3. 同类缺席 FPR@95（阈值只在 val 上取），↓

所有其他指标都是辅助指标，全部报告，不挑着报。定义见 `conf/eval/protocol_v1.yaml` 和 `src/warden/eval/`。
辅助指标中与文献对齐的两项：SL-CBM 软指标 iou 与 prec_iou 同时报告（ADR-010）；Part Specificity 采用 MPPO（Aniraj 2026 式 2，按 GT mask 适配，k* 在 val 上选）。

### 3.1 主设置与预注册消融（ADR-013）
- 主设置：所有部件挂在 stride 16（dilated layer4），g = r = 1 格。
- 预注册消融：stride 8（概念层接 layer3 输出、上采样或 dilation 使 s_p 翻倍），在 WARDEN 与 A 上各跑；预测 stride 8 下 WARDEN − A 的 SL 改善大于 stride 16（P3 混叠律，审计显示 stride 16 下中位 η ≈ 1）。
- 其他消融（g ∈ {0,1,2}、r ∈ {1,2}、去掉 SNR / CFAR / q、初始化、m）均为 exploratory，不进主结论。

## 4. 假设与证伪条件（H1–H7，见 EXPERIMENT_PLAN §3）
- H1：B vs A。预测 B 的 BF 优于 A，三个主指标与 A 等价（TOST，等价界 δ_SL = 0.02、δ_AP = 0.02、δ_FPR = 0.03，绝对值，部件宏平均）。若 ≥2 个主指标显著优于 A，预测被证伪。
- H2：C 不显著优于 B。
- H3：WARDEN vs A，在 ≥2 个主指标上 Holm 校正后 CI 不跨 0，且方向一致。
- H4：C5 > A（SL），且报告 C5 解释的 SL 增益比例（阈值 70%）；比较 WARDEN vs C5、WARDEN vs D3。
- H5：WARDEN 的 FPR@95 < A；conformal 实测 FPR ≤ α + 2·SE，α ∈ {0.01, 0.05, 0.1}。
- H6：Spearman ρ(预测 Δ, 实测 Δ) 的留一部件 95% CI 下界 > 0；β1、β2、β3 > 0。
- H7：top-1 差的 95% CI 下界 > −0.5pp；DR、选择性 > A。

## 5. 事前预测表（冻结 R50 特征）
来源：`scripts/theta_prior.py` → `results/prereg/theta_table.csv`。条件：ImageNet `resnet50.a1_in1k`、stride 16、g = r = 1 格、train 中随机 3000 张图、PCA 降到 256 维、岭参数 1e-3·tr(S)/d。
预测分 = z(1 − cos²θ_p) + z(log s_p) + z(q_p)（等权）。预注册的预测是**排序**：预测分越高，WARDEN 相对 A 的 SL 改善越大（H6 用 Spearman 检验）；对 s_p < 2 的部件，预测 Δ_p ≈ 0 或 < 0（P3）。

| 部件 | cos²θ_p | D*_p | D_IO(w_R) | MLP − 线性 AUC | s_p | q_p | 预测分 | 预测排序 |
|---|---|---|---|---|---|---|---|---|
| wings | 0.785 | 1.75 | 1.38 | +0.019 | 2.98 | 0.897 | +2.51 | 1 |
| floppy-ears* | 0.801 | 2.79 | 2.23 | +0.040 | 2.67 | 0.878 | +1.47 | 2 |
| mane | 0.753 | 2.08 | 1.57 | +0.021 | 2.25 | 0.860 | +1.33 | 3 |
| wheels | 0.813 | 2.72 | 2.21 | +0.010 | 2.57 | 0.868 | +0.92 | 4 |
| long-snout | 0.780 | 2.59 | 2.02 | +0.040 | 1.80 | 0.870 | +0.47 | 5 |
| horns | 0.738 | 3.18 | 2.35 | +0.001 | 1.89 | 0.798 | −0.41 | 6 |
| tail | 0.786 | 1.60 | 1.26 | +0.026 | 1.73 | 0.838 | −0.51 | 7 |
| ears | 0.805 | 2.06 | 1.66 | +0.040 | 1.85 | 0.833 | −0.74 | 8 |
| colored-eyes | 0.727 | 5.46 | 3.97 | +0.001 | 1.32 | 0.803 | −1.14 | 9 |
| beak* | 0.592 | 12.96 | 7.68 | −0.021 | 0.83 | 0.754 | −1.43 | 10 |
| text | 0.816 | 2.08 | 1.70 | −0.008 | 1.53 | 0.790 | −2.48 | 11 |

\* 单列部件。beak 只有 162 个内部格（少于 256 维），D* 很可能因小样本而虚高；colored-eyes 也有这个风险。
P1 检验：所有部件的 MLP − 线性 AUC 差都 ≤ 0.04 < 0.05，线性近似成立。

## 6. 检验方法
- 图像级配对：Wilcoxon 符号秩；seed 级：Wilcoxon（n = 10）。
- CI：层次 bootstrap（seed → 图像），10⁴ 次。
- 多重比较：每个假设内部 Holm 校正。
- 效应量：Cliff's δ（图像级）、配对 Cohen's d（seed 级）。
- H6：分析单元为 (部件, 类别)；留一部件交叉验证；置换检验 10⁴ 次。

## 7. 预算、seed、超参数
- seeds：`conf/seeds.yaml` = [0..9]。关键 6 臂 × R50 用 10 个，其余 5 个，试错 3 个。
- 搜索：每臂 16 次 Optuna TPE，只在 val 上选；目标为 AP − SL，约束 top-1 ≥ A − 0.5pp。
- 辅助梯度定标：第 0 步辅助梯度范数 = CE 梯度范数的 30%；只搜共享缩放系数。

## 8. 排除与停止规则
- 训练发散（loss NaN，或 top-1 < 随机猜测 + 5pp）的 run 记入日志，用同一 seed 重跑一次；再失败则在报告中列出，不替换 seed。
- 同类缺席样本 < 30 的 (部件, 类别) 组单列，不进平均。
- 测试集每臂主表只评估一次（logs/TEST_ACCESS.log 记录）。
- 门槛不通过时按 EXPERIMENT_PLAN §18 pivot，不追加未预注册的臂来"救"结果；新增的臂一律标为 exploratory。

## 9. 冻结声明
本文件在 git tag `prereg-v1` 处冻结（2026-11-29），定稿前尚未进行任何正式训练（只有 CPU 冒烟，见 EXPERIMENT_LOG）。此后的任何改动只能追加，并且需要 ADR。
