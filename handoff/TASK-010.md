# TASK-010 · final_eval 驱动（测试集评估）
- ANCHOR 条款：A3、A4
- 假设与门槛：G1 前（主表只在 Phase 4 用）
- 负责：implementer 写代码；**只有你**运行
- 内容：在 `scripts/final_eval.py` 记录访问之后：加载 checkpoint → 用 val 上的 TPR95 阈值计算 test 同类缺席 FPR；用 calib 计算 conformal 阈值（split / Mondrian / PAC），在 test 缺席图上测实际 FPR；主指标与辅助指标全部写到 `results/final/<run_id>.json`，eval 版本记进每一行
- 验收命令：在合成 checkpoint + 合成 split 上运行 `pytest -q tests/test_final_eval.py`（不读真实 test）
- 范围外：任何调参
- 截止：2027-01-10
