---
name: metric-audit
description: After any change to src/warden/eval/ or tests/golden/, run golden tests, refresh EVAL_MANIFEST, and cross-check against reference implementations (Quantus, SL-CBM C-IoU, TorchCP). Produces a diff report.
---
# metric-audit

1. 确认权限：如果 `git tag -l eval-v1.0` 有输出，且 `.unlock/EVAL` 不存在，就停止，写进 handoff/。
2. `pytest -q tests/test_golden_metrics.py tests/test_metrics_props.py tests/test_conformal.py`
3. 改了指标：先在 `tests/golden/cases.py` 写手推推导注释和期望值，再改代码。
4. `python scripts/manifest.py eval`，然后 `python scripts/manifest.py eval --check`。
5. 交叉核对（需要 `.[crosscheck]`）：pointing game、Energy-in-Mask 对照 Quantus；C-IoU 对照 SL-CBM 官方实现；split conformal 对照 TorchCP。差异 > 1e-6 的逐条列出原因。
6. 输出差异报告：改了什么、金标准变化、交叉核对结果、受影响的结果表（需要重跑的 eval 版本）。
