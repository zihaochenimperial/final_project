# Mechanism Gate resolution axis: cost and pre-training predictions (2026-11-29, before any training)

Request (chat side): extend the stride 8 vs 16 control to stride 32 / 16 / 8 (R18; region-only, part-boundary, and the
inward shift at each resolution's recommended d); write predictions before training; estimate cost; alternative
stride 16 with 448-px input. Evidence: `results/audit/resolution_predictions.json` (script
`scripts/audit/resolution_predict.py`, 400 val images = 712 part instances, no model); benchmarks below (100-step
epochs of the part-boundary arm on real data, results discarded). Code change: `data.image_size` now reaches the
dataset (default 224 unchanged; test `test_dataset_resolution_axis`).

## 1. Cost on this laptop (RTX 3070 Ti 8 GB, 15 GB host RAM)
| setting | s / step (batch 64) | full 30-epoch run* | GPU peak (PyTorch / whole card) | notes |
|---|---|---|---|---|
| stride 16, 224 (reference) | 0.294 | 0.60 h | 2.35 GB / 4.3 GB | pilot-measured 0.53–0.61 h |
| stride 32, 224 | 0.303 | ≈ 0.62 h | 2.13 GB / 4.1 GB | data-loader bound, same as 16 |
| **stride 8, 224** | 0.386 | **≈ 0.79 h** | 3.72 GB / 5.6 GB | fits comfortably |
| stride 16, 448, batch 64 | 2.60 | ≈ 5.3 h | 9.0 GB (> 8 GB, spills to shared memory) | not viable |
| stride 16, 448, batch 32 (×2 accumulation) | 0.33 per 32 → 0.66 per 64 | ≈ 1.3 h | 4.45 GB / 6.1 GB | needs gradient accumulation (not implemented) and BatchNorm then sees 32 images, not 64 — a confound; 16 data workers exhausted host RAM (worker killed), 8 workers peak 7.4 GB |
*scaled from the benchmark by the pilot's measured 0.6 h at stride 16.

**Recommendation: stride 8 at 224 px.** It costs +30 % per run, fits in memory, and is geometrically equivalent to the
448-px alternative (table 2: the two rows agree to within 0.05 px), which would cost more and add a batch-size confound.

## 2. Pre-training predictions
Quantities are for the part-boundary target as a feature map of the given resolution can express it (least-squares
projection onto bilinearly upsampled maps) — the same computation that, at stride 16, predicted +3.4 px against the
**+2.8 to +3.9 px** later measured on the trained models (`docs/audit/D1-D5.md` D1, `docs/audit/IBS_TARGETS.md`). All in
224-px units.

| setting | cell | σ of upsampling (measured / s/√6) | predicted outward shift of the boundary arm's learnable mass | share of that mass in the SL annulus (16–32 px) | inside the part |
|---|---|---|---|---|---|
| stride 32 | 32 px | 13.07 / 13.06 | **+10.0 px** | **16.9 %** | 24 % |
| stride 16 | 16 px | 6.54 / 6.53 | **+3.7 px** | 2.2 % | 35 % |
| stride 8 | 8 px | 3.28 / 3.27 | **+1.3 px** | 2.6 % | 42 % |
| stride 16, 448 input | 8 px | 3.27 | +1.2 px | 2.4 % | 42 % |

Inward shift scaled with the cell (d × s / 16): mean position of the learnable mass (224-px units)

| setting | d grid (224-px units) | d = 0 | d = 4·s/16 | d = 6·s/16 | d = 8·s/16 |
|---|---|---|---|---|---|
| stride 32 | 0, 8, 12, 16 | +9.9 | +8.7 | +8.4 | **+8.2 (still outside)** |
| stride 16 | 0, 4, 6, 8 | +3.4 | +1.9 | +1.2 | +0.6 |
| stride 8 | 0, 2, 3, 4 | +0.9 | +0.0 | −0.8 | −1.6 (inside) |

### Two predictions, recorded before training
- **H-linear (chat side):** the boundary arm's outward shift and its leakage gap over region-only scale roughly linearly
  with stride (σ_up 13.1 / 6.5 / 3.3 px), and the best inward shift scales by the same factor.
- **P-geometry (this computation):**
  1. the outward shift grows **faster than linearly**: +1.3 → +3.7 → +10.0 px (× 2.9 and × 2.7 per doubling, not × 2);
  2. the leakage driver in the fixed SL annulus is **not proportional**: ≈ 2 % at strides 8 and 16, **17 % at stride 32**
     (the 16-px guard absorbs the blur until the cell is wider than the guard) — so the leakage gap should be similar at
     8 and 16 and much larger at 32;
  3. a cell-scaled inward shift does **not** transfer: at stride 32 no shift in the grid moves the learnable mass inside
     the part (most parts are thinner than one 32-px cell; clipping), at stride 8 the smallest non-zero shift already does.
     The best shift should therefore be **set by the position of the learnable mass, not by s/16**.
- Caveat: the least-squares projection rings slightly (small positive lobes far out), which is why stride 8 shows 2.6 %
  vs 2.2 % in the annulus; read differences below ≈ 1 percentage point as zero. These are predictions about the target
  geometry; the trained network adds its own blur (D1 measured σ_b ≈ 7 px at stride 16, close to σ_up).
- What the experiment measures to decide: the fitted edge position c and σ_b of the radial profile (D1 method) and the
  paired SL gap, per stride.

## 3. Proposed matrix and budget
Region-only, part-boundary, and the inward shift at one d per stride, × strides 32 and 8 (stride 16 comes from the
Screening Gate) × development seeds 0–2, each arm at its Screening-selected auxiliary scale (no new search):
18 runs ≈ 9 × 0.62 h + 9 × 0.79 h ≈ **12.7 GPU·h** (Mechanism Gate budget 39 GPU·h).
The d per stride is a decision: by H-linear it is d*(16) × s/16; by P-geometry it is the smallest grid d whose learnable
mass sits at or inside the boundary (stride 8: 2 px; stride 32: none in the grid — report the stride-32 inward arm as a
predicted failure).
