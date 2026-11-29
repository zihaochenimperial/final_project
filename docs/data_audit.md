# Phase 0 数据审计（TASK-002 / TASK-003）

> 生成：`scripts/audit_masks.py`（2026-11-29）。只读 train/val/calib，脚本内用 TestSetGuard 断言没有 test id。原始数字在 `results/audit/`。
> 人工目检用的叠加图在 `cache/audit_visual/<part>.jpg`（每部件 50 张，不进 git，因为 RIVAL10 许可不允许再分发）。**目检需要你本人完成**。

## 1. 数据与切分
- 来源：Box 上的官方 rival10.zip，sha256 = `91d5ac026e9246be9dc33ba4b841cc81e56c232fb6f5c74ae139439b81179ad8`（GPU 服务器重新下载后先核对这个值）。
- 计数：train 21,098 / test 5,286，与论文一致（`scripts/build_index.py` 有断言）。
- mask 解码：`warden.data.rival10.decode_mask` 与官方 `LocalRIVAL10.save_uri_as_img` 逐像素一致（`tests/test_rival10_adapter.py`；在真实数据上抽查 157 个 mask，差异为 0）。
- 切分 `splits/rival10_v1.json`（seed 0，按类分层 80/10/10）：train 16,876 / val 2,111 / calib 2,111 / test 5,286。计划写的是 16,878 / 2,110 / 2,110，差异来自按类四舍五入。sha256 = `db8e02781343b5b4a1403f0f4dc012654d6f1af1f9bd799b0b814728d4a201a8`。
- **数据哈希清单 `data/MANIFEST_rival10_v1.sha256` 还没生成**：按规则只能由你生成，见第 6 节的命令。

## 2. 部件统计（train；s_p = √面积 / 16）

| part | same-class 组（train 流行率 ≥ 5%） | n_present (train) | 中位 s_p @16 | 中位 η | 中位 κ | 顶点密度 | 中位 q | 多连通 % | calib 同类缺席 | 标签/mask 不一致 | G0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long-snout | dog, equine, deer | 4122 | 1.80 | 1.00 | 4.73 | 0.087 | 0.870 | 22.9 | 126 | 0/0 | ✅ |
| wings | plane, bird | 3033 | 2.98 | 0.93 | 6.61 | 0.061 | 0.897 | 38.4 | 43 | 0/0 | ✅ |
| wheels | truck, car, plane | 4125 | 2.57 | 1.00 | 6.96 | 0.097 | 0.868 | 92.0 | 102 | 0/0 | ✅ |
| text | truck, car, plane, ship | 3422 | 1.53 | 1.00 | 6.18 | 0.096 | 0.790 | 62.6 | 391 | 0/0 | ✅ |
| horns | deer | 1273 | 1.89 | 1.00 | 8.58 | 0.088 | 0.798 | 42.0 | 45 | 0/0 | ✅ |
| floppy-ears | dog | 1623 | 2.67 | 0.96 | 7.21 | 0.074 | 0.878 | 69.7 | **12** | 0/0 | ❌ |
| ears | cat, dog, equine, deer | 6400 | 1.85 | 1.00 | 6.75 | 0.097 | 0.833 | 74.3 | 56 | 0/0 | ✅ |
| colored-eyes | cat, dog, frog | 2067 | 1.32 | 1.00 | 6.06 | 0.120 | 0.803 | 76.3 | 377 | 0/0 | ✅ |
| tail | cat, dog, equine, deer, bird | 3522 | 1.73 | 1.00 | 5.94 | 0.079 | 0.838 | 21.1 | 632 | 0/0 | ✅ |
| mane | equine | 1420 | 2.25 | 1.00 | 6.97 | 0.083 | 0.860 | 38.2 | 52 | 0/0 | ✅ |
| beak | bird | 1645 | **0.83** | 1.00 | 4.53 | 0.125 | 0.754 | 11.2 | **10** | 0/0 | ❌ |

s_p 的四分位（train）：beak 0.62–1.06；colored-eyes 0.94–1.80；text 1.04–2.36；tail 1.15–2.42；ears 1.17–2.89；long-snout 1.19–2.90；horns 1.26–2.74；mane 1.54–3.14；wheels 1.61–3.28；floppy-ears 1.79–3.81；wings 2.11–3.95。

## 3. 同类缺席（calib）与 Mondrian 可行性
- 同类组 = train 中该部件流行率 ≥ 5% 的类别。这个阈值是我提议的，需要写进 PREREG。流行率矩阵见 `results/audit/prevalence.csv`。
- (部件, 类别) 组中样本 < 19 的有：ears×cat 15、ears×deer 6、ears×dog 8、wheels×truck 16、beak×bird 10、floppy-ears×dog 12。这些组在 α = 0.05 下只能回退到部件级阈值。
- 样本 < 30 的组按 PREREG 要单列，不进平均：上面这些组，再加上 long-snout×equine 26、ears×equine 27、wheels×car 20、wings×bird 22、wings×plane 21。
- 完整计数见 `results/audit/absent_counts.csv`。

## 4. 主要发现（需要你决定）
1. **G0 形式上通过：11 个部件中 9 个达标**（需要 ≥ 6，目标 8）。
   - floppy-ears 只因缺席样本不足而落选（12 < 19）；在 α = 0.1 下（需要 ≥ 9）它能通过。
   - beak 同时卡在尺度（0.83 < 1）和缺席数（10）上。
2. **混叠比计划预计的严重。** 在 stride 16 下，9 个部件的中位 s_p 只有 1.3–3.0，中位 κ 有 4.5–8.6，几乎所有部件都满足 s_p < κ，中位 η ≈ 1（被部件触及的特征格几乎全是混合格）。
   - P3 预测：在这个区间里，边界项和环带项的收益会被大幅衰减。这意味着主假设 H3/H4 在 stride 16 下的效应可能整体偏小。
   - 这既是风险，也正是 H6 预测律要检验的东西。
   - 可选应对（不由我决定）：
     - (a) 维持 stride 16，按计划把混叠作为预测律的自变量；
     - (b) 把 IDEA-002 多尺度 / stride 8 提前作为主设置的消融，stride 8 下 s_p 翻倍；
     - (c) 把 PartImageNet（部件更大）提前作为第二主数据。
3. 标签和 mask 完全一致：没有"标为存在却无 mask"的情况，也没有反过来的情况。
4. 多连通比例很高：wheels 92%、ears 74%、colored-eyes 76%。环带按并集计算（protocol 已规定）。

## 5. 人工目检（每部件 50 张，你来填）
叠加图：`cache/audit_visual/<part>.jpg`，对应的 id 在 `<part>_ids.txt`。我抽看了 beak，红色 mask 与鸟喙对齐良好。

| 部件 | 粗 polygon 占比 | 漏标 / 错标 | 备注 |
|---|---|---|---|
| | | | |

## 6. 需要你执行的冻结动作（在 GPU 服务器上，见 docs/GPU_RUNBOOK.md §0）
```bash
python scripts/manifest.py data --root data/raw/rival10
```
```bash
git add data/MANIFEST_rival10_v1.sha256 && git commit -m "Freeze RIVAL10 data manifest v1"
```

## 7. G0 判定建议
- 建议：**PASS**，纳入 9 个部件（long-snout、wings、wheels、text、horns、ears、colored-eyes、tail、mane）。
- floppy-ears 和 beak 作为"单列"部件，只在 α = 0.1 或部件级分析中报告，不进主平均。
- 签字见 `DECISIONS.md`，同时请对第 4 节第 2 点做出选择。
