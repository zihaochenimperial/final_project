# TASK-104 · Fairness and reproducibility audit of the pilot

Evidence: `results/audit/D0_fairness.json`. Script: `scripts/audit/fairness_audit.py` (reads the resolved config
stored in each checkpoint and the pilot run JSONs; replays the set-up prefix of `engine.run`).

| # | item | verdict | evidence |
|---|---|---|---|
| 1 | **config diff** between arms (same seed) | **PASS** | only `arm.*` keys differ (part-boundary: `arm.boundary.*`; WARDEN: `arm.snr/cfar/annulus/flux/test_threshold`); zero non-arm differences, both seeds |
| 2 | **tuning count** | **PASS** | `n_search_trials = 0` for all six runs (all on default parameters) |
| 3 | **parameter count** | **PASS** | 13,541,962 for every run (losses add no parameters) |
| 4 | **training length** | **PASS** | 7890 steps, 30 epochs, batch 64 for every run |
| 5 | **auxiliary-gradient calibration** | **PASS (as designed) — but see finding A** | every auxiliary term at 0.300 of the CE gradient at step 0 |
| 6 | **same seed → same initial weights across arms** | **PASS** | identical weight hash for region-only / part-boundary / WARDEN (seed 0) |
| 7 | **same seed → same data across arms** | **PASS** | first 3 batches (images, masks, labels) hash-identical across the three arms |
| 8 | **resume state completeness** | **PASS** | model, optimizer, scheduler, AMP scaler, loss buffers (CFAR queue/τ, SNR EMA), step, epoch, RNG (python, numpy, torch CPU + CUDA) |
| 9 | **resume reproduces the data an uninterrupted run would see** | **FAIL in the pilot → fixed for future runs** | finding B |
| 10 | **code identical across the pilot's two commits** | **PASS** | `git diff 633032e cbc4c3c -- src scripts conf` is empty (the second commit only recorded the pause) |
| 11 | **RIVAL10 ∩ ImageNet pre-training** | **RISK (known)** | finding C |

## Finding A — the boundary arm gets more total auxiliary push
Calibration is per term (each term's step-0 gradient = 30 % of CE's), so total auxiliary pressure grows with the
number of terms: region-only 2 terms, part-boundary 3, WARDEN 4. This matches the v2 fairness rule as written
(EXPERIMENT_PLAN §6.3) but it is a confound for "boundary supervision helps recognition": part of the gain could be
"more auxiliary training of the concept layer", independent of *where* the extra target lies. The misplaced-contour
control (same loss, same pixel count, wrong place) planned in PLAN_v3 separates the two; a "region-only with
matched total auxiliary budget" control is a cheap addition for the Screening Gate (decision for the human).

## Finding B — resumed runs saw a different sample order (pilot: WARDEN seed 0, epochs 23–30)
With the pilot's loader (shuffle + persistent workers), restoring the RNG at an epoch boundary and building a new
loader does **not** reproduce the next epoch: toy replay with the same settings gave first batches
`[7, 23, 61, 24, 41, 11, 38, 21]` uninterrupted vs `[56, 31, 59, 60, 38, 12, 49, 61]` resumed
(`resume_order_replay`). The CPU bit-identity test passed only because it used `num_workers = 0`.
Consequence: in the pilot, the WARDEN seed-0 run's last 8 epochs are not data-paired with the other seed-0 runs
(statistically equivalent, but the paired design assumes identical data).
**Fix (in this branch):** the train loader now owns a generator re-seeded from (seed, epoch) at the start of every
epoch, and workers are re-created each epoch (`src/warden/engine.py`, `epoch_seed`), so each epoch's order *and*
worker augmentation seeds depend only on (seed, epoch). Test: `tests/test_resume.py::test_epoch_data_depends_only_on_seed_and_epoch`;
measured overhead ≈ 0 (5.5–6.7 s per 20-step epoch, as before). This changes the data stream relative to the pilot,
which is fine because every Screening run is new.

## Finding C — 96 % of RIVAL10 images were in the backbone's pre-training set
RIVAL10 file names follow ImageNet-1k naming: train split 96.3 %, val 96.2 %, calib 95.6 % are ImageNet **train**
images (`nXXXXXXXX_nXXXXXXXX_k`), the rest ImageNet val images. `resnet18.a1_in1k` was trained on ImageNet-1k train,
so the backbone has seen almost every image with its class label (not with part labels). This inflates top-1 (all
runs ≈ 98 %) and is the reason the plan keeps a from-scratch R18 control; it affects all arms equally, so it is not an
arm-vs-arm unfairness, but absolute classification numbers must not be compared with other datasets.
