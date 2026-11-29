# TASK-010 · final_eval 驱动（测试集评估）
- ANCHOR 条款：A3、A4
- 假设与门槛：G1 前（主表只在 Phase 4 用）
- 负责：implementer 写代码；**只有你**运行
- 内容：在 `scripts/final_eval.py` 记录访问之后：加载 checkpoint → 用 val 上的 TPR95 阈值计算 test 同类缺席 FPR；用 calib 计算 conformal 阈值（split / Mondrian / PAC），在 test 缺席图上测实际 FPR；主指标与辅助指标全部写到 `results/final/<run_id>.json`，eval 版本记进每一行
- 验收命令：在合成 checkpoint + 合成 split 上运行 `pytest -q tests/test_final_eval.py`（不读真实 test）
- 范围外：任何调参
- 截止：2027-01-10

## 状态（2026-11-29）
- ✅ `src/warden/final.py`（collect / summarize）与 `scripts/final_eval.py` 已实现：FPR@95 阈值取自 val，conformal 阈值取自 calib（split、Mondrian、PAC），结果写到 `results/final/<run_id>.json`
- ✅ `tests/test_final_eval.py` 只用合成记录（200 次重复，conformal 平均 FPR ≤ α）；智能体从未运行 final_eval.py
- ⬜ P0 的测试集定位评估（Grad-CAM，没有 presence logit）尚未写进 final_eval，留到 G1 前补
