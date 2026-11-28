# TASK-004 · 事前 θ_p / D*_p / 探针差距
- ANCHOR 条款：A5、A6
- 假设与门槛：H6（预注册）
- 负责：implementer
- 方法：在冻结的 R50（stride 16）上，取 train 集每个部件的 I / O_{1,1} / F 像素特征，估计矩，然后调用 `warden.theory.deflection` 计算 cos²θ_p（region-only 的 π_O 按面积）、D*_p；再比较线性探针与 MLP 探针的 I-vs-O AUC。
- 验收命令：`pytest -q tests/test_theory.py`，并产出 `results/prereg/theta_table.csv`
- 范围外：用 val/calib/test 的特征
- 截止：2026-12-13
- 交接：把表写进 PREREG §5（打 tag 之前）
