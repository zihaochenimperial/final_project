# Phase 0 数据审计（TASK-003）

> 由 `scripts/audit_masks.py` 生成主表，人工目检的结论写在下方。所有数字只来自 train/val/calib，不碰 test。

## 1. 切分
- splits/rival10_v1.json sha256：`TODO`
- 计数：train ___ / val ___ / calib ___ / test ___

## 2. 部件统计（粘贴 results/audit/part_summary.md）
TODO

## 3. (部件, 类别) 缺席计数
见 results/audit/absent_by_part_class.csv。平凡组（该类几乎从不出现这个部件）单独列出：TODO

## 4. 人工目检（每部件 50 张）
| 部件 | 粗 polygon 占比 | 漏标 / 错标 | 备注 |
|---|---|---|---|

## 5. G0 判定建议
- 满足条件的部件数：___（需要 ≥ 6，目标 8）
- 建议：PASS / FAIL → pivot（α = 0.1、合并类别、PartImageNet 升为主数据）
- 签字见 DECISIONS.md
