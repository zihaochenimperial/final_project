---
paths:
  - "src/warden/eval/**"
  - "conf/eval/**"
  - "tests/golden/**"
---
# 评测代码规则（尺子）
- 这里是 eval-v1.x 冻结区。tag `eval-v1.0` 之后，没有 `.unlock/EVAL` 时 hook 会拦截编辑。唯一允许的修改者是 metric-auditor。
- 改尺子的流程：人工创建 `.unlock/EVAL` → 修改代码并同步更新 `tests/golden/cases.py`（手推金标准值写在注释里）→ `python scripts/manifest.py eval` → 升 `EVAL_VERSION` → 写 ADR → 人工删除 `.unlock/EVAL` → 重跑所有用到旧版本的数字。
- 金标准值必须手推，不能用被测代码计算。误差 ≤ 1e-6。
- 只用 numpy/scipy。社区库（Quantus、TorchCP、SL-CBM）只出现在 tests/ 的交叉核对里。
- 冻结前每次修改都要重新生成 EVAL_MANIFEST.json，否则 CI 会失败。
