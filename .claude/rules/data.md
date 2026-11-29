---
paths:
  - "src/warden/data/**"
  - "scripts/build_cache.py"
  - "scripts/make_splits.py"
  - "splits/**"
---
# 数据与切分规则
- 原始数据在服务器上只读，不进 git；`data/MANIFEST_rival10_v1.sha256` 已在用户授权下生成并提交（ADR-012），之后智能体不改。
- `splits/rival10_v1.json` 一旦生成就冻结：make_splits.py 拒绝覆盖。要改，只能写 ADR 并新建 `rival10_v2.json`。
- 测试集只能由 `scripts/final_eval.py` 读取。任何 dataloader 都要先调用 `TestSetGuard.check(ids)`。
- 缓存只由 build_cache.py 写入，按 `<mask_hash>_<code_version>` 分目录；代码版本变了就写新目录，不覆盖。
- q_p 只用 mask 自身的统计量，不看图像，也不看模型。
