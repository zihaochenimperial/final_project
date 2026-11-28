---
paths:
  - "paper/**"
---
# 写作规则
- 论文里的数字只能 `\input{tables/*.tex}`，这些 .tex 由 scripts/make_tables.py 生成。不手抄数字。
- 每个结论句都要能追溯到 results/ 中的文件；没有经过人工对照原始日志确认的结论不写。
- "事先预测"只引用 tag prereg-v1 对应的 PREREG.md。
- 引用 PPC（2611.02305）、Wang TIP 2024、Contextrast，并正面说明区别；不把"边界加权"或"conformal 阈值"单独写成贡献。
