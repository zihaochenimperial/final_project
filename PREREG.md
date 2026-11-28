# PREREG.md · 预注册（状态：DRAFT）

> 在 Phase 1 第一次正式训练前定稿 → `git tag prereg-v1` → 上传 OSF 取时间戳。tag 之后 hook 会拦截修改，本文件只能追加（追加需要 ADR）。
> 论文中的"事先预测"只引用 tag 对应 commit 的本文件。

## 1. 元信息
- 版本：prereg-v1（未打 tag）
- 数据切分：`splits/rival10_v1.json`，sha256 = `TODO（make_splits.py 生成后填写）`
- eval 版本：eval-v1.0，commit = `TODO`
- 分析代码 commit：`TODO`
- OSF 链接：`TODO`

## 2. 纳入的部件（Phase 0 审计后填写）
| 部件 | 局部 mask | 中位 s_p（stride 16） | calib 缺席数 n_p | q_p | 纳入 | 理由 |
|---|---|---|---|---|---|---|
| TODO | | | | | | |

纳入规则（事先写死）：局部 mask（排除 7 个整物体属性）；calib 中缺席图 ≥ 19；stride 16 下中位 s_p ≥ 1。

## 3. 主指标（三个，冻结）
1. Surround Leakage（g = r = 16 px），↓
2. 部件识别 AP（宏平均），↑
3. 同类缺席 FPR@95（阈值只在 val 上取），↓

所有其他指标都是辅助指标，全部报告，不挑着报。定义见 `conf/eval/protocol_v1.yaml` 和 `src/warden/eval/`。

## 4. 假设与证伪条件（H1–H7，见 EXPERIMENT_PLAN §3）
- H1：B vs A。预测 B 的 BF 优于 A，三个主指标与 A 等价（TOST，等价界 δ_SL = `TODO`、δ_AP = `TODO`、δ_FPR = `TODO`）。若 ≥2 个主指标显著优于 A，预测被证伪。
- H2：C 不显著优于 B。
- H3：WARDEN vs A，在 ≥2 个主指标上 Holm 校正后 CI 不跨 0，且方向一致。
- H4：C5 > A（SL），且报告 C5 解释的 SL 增益比例（阈值 70%）；比较 WARDEN vs C5、WARDEN vs D3。
- H5：WARDEN 的 FPR@95 < A；conformal 实测 FPR ≤ α + 2·SE，α ∈ {0.01, 0.05, 0.1}。
- H6：Spearman ρ(预测 Δ, 实测 Δ) 的留一部件 95% CI 下界 > 0；β1、β2、β3 > 0。
- H7：top-1 差的 95% CI 下界 > −0.5pp；DR、选择性 > A。

## 5. 事前预测表（冻结 R50 特征，TASK-004 填写）
| 部件 | cos²θ_p | D*_p | 线性−MLP AUC 差 | s_p | q_p | 预测 Δ_p（SL） | 预测符号 |
|---|---|---|---|---|---|---|---|
| TODO | | | | | | | |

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
