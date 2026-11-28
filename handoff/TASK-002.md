# TASK-002 · 生成并冻结切分
- ANCHOR 条款：A1
- 假设与门槛：G0
- 负责：data-auditor
- 验收命令：`python scripts/make_splits.py --index index.csv`，输出计数接近 16,878 / 2,110 / 2,110 / 5,286；`pytest -q tests/test_splits.py`
- 范围外：调整比例（比例已在 ADR-003 中冻结）
- 截止：2026-12-06
- 交接：把 sha256 写进 PREREG §1；提交 splits/rival10_v1.json
