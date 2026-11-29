# TASK-001 · 下载 RIVAL10，建立 MANIFEST，写数据适配器
- ANCHOR 条款：A1
- 假设与门槛：G0
- 负责：你（下载、只读权限、提交 MANIFEST）+ implementer（适配器）
- 输入：RIVAL10 官方发布（Moayeri et al., CVPR 2022）
- 步骤：
  1. 下载到服务器 `data/raw/rival10/`，运行 `python scripts/manifest.py data --root data/raw/rival10`，提交 `data/MANIFEST_rival10_v1.sha256`，然后 `chmod -R a-w data/raw/rival10`。
  2. implementer 写 `src/warden/data/rival10.py`，生成两个索引：`index.csv`（id,class,orig_split）和 `parts.csv`（id,class,split,part,present,mask_path）。
- 验收命令：`python scripts/manifest.py data --root $WARDEN_DATA_ROOT --check`；`pytest -q tests/test_rival10_adapter.py`（由 implementer 新增，核对 26,384 = 21,098 + 5,286）
- 范围外：训练；任何对测试集图像内容的统计
- 截止：2026-12-05
- 交接：EXPERIMENT_LOG 记一行；PLAN 勾掉

## 状态（2026-11-29）
- ✅ 已下载（Box，zip sha256 91d5ac02…79ad8）；适配器 `src/warden/data/rival10.py` 解码结果与官方逐像素一致；`data/index/rival10_index.csv` 计数 21,098 / 5,286
- ⬜ **由你生成并提交** `data/MANIFEST_rival10_v1.sha256`（智能体生成被拦截，符合规则）：`python scripts/manifest.py data --root data/raw/rival10`
