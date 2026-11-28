# IDEA-003 · 把 SurroundNP 即插即用到 SL-CBM
- 观察到的现象：审稿人可能会质疑这个损失只适用于 CNN 滤波器结构。
- 一句话机制：在 SL-CBM 的概念显著图上加 L_SNR + L_CFAR。
- ANCHOR 条款：A3
- 最近邻工作与区别：SL-CBM（AAAI 2026）本身没有边界项和缺席校准。
- 最便宜的证伪实验：在 SL-CBM 官方代码里加一项损失，在 RIVAL10 上跑。
- 杀死条件：C-IoU 和 SL 都没有变化。
- 成本上限：1 天。
- 判决：待定
