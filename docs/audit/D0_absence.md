# TASK-102 · Loss terms and gradients on part-absent vs part-present pairs

Evidence: `results/audit/D0_absence_grad.csv` (per run × term), `results/audit/D0_absence_cos.csv` (gradient
cosines per batch). Script: `scripts/audit/absence_grad.py` — six pilot checkpoints, 6 val batches × 64 images,
no augmentation, gradients w.r.t. the concept layer (conv + BN), each term multiplied by the run's own λ
(from the pilot run JSON).

## Question: does the part-boundary arm get extra negative gradient on part-absent images?
**No — exactly zero extra.** Verified two ways:
- **Code**: the boundary target exists only for pairs that are present *and* have a mask
  (`src/warden/losses/boundary.py:48-56`); absent pairs get no boundary loss at all. Same for the region Dice
  (`src/warden/losses/region.py:8-10`) and WARDEN's SNR (`src/warden/losses/warden.py`, `valid = present > 0`).
- **Hand check**: every one of those terms evaluated on a batch with all parts marked absent returned exactly 0
  loss (36 batch × run checks, all PASS).

So on absent pairs the part-boundary arm and the region-only arm train with the **same single term** (presence BCE,
same form, same λ per seed). Measured λ-weighted gradient norm from absent pairs:

| run | region-only | part-boundary | WARDEN presence | WARDEN CFAR (absent hinge) |
|---|---|---|---|---|
| seed 0 | 0.546 | 0.471 | 0.358 | **0.601** |
| seed 1 | 0.461 | 0.408 | 0.339 | **0.540** |

The part-boundary arm's absent-pair gradient is slightly *smaller* (its absent-pair loss is already lower: 0.96 / 1.08
vs 1.00 / 1.12). **The recognition gain of boundary supervision therefore cannot come from extra supervision on
absent images**; it has to come through the present-only boundary term reshaping the shared concept response.
WARDEN, by contrast, *does* add an absent-pair term (CFAR hinge, larger than its presence term).

## Term definitions on absent / all-zero targets (from code)
| term | absent pairs | all-zero target | reduction | clipped-to-0 share |
|---|---|---|---|---|
| presence BCE | yes (target 0) | standard BCE | mean over all B×P pairs | 0.03–2.3 % of pairs < 1e-6 |
| region Dice | excluded | — (excluded) | mean over valid pairs | — |
| boundary (HED class-balanced BCE) | excluded | would give β = 1 → zero weight, but never reached | mean over valid pairs | — |
| WARDEN SNR | excluded | — | mean over parts with ≥ 4 inside and ≥ 4 annulus cells | — |
| WARDEN CFAR | absent hinge softplus((max Z̄ − τ)/T) | — | mean over (part, side) terms | — |
| EMA / stop-grad | SNR: EMA variance is detached, the batch variance keeps its gradient; CFAR: τ is stop-grad by design (`warden.py:_push` under `no_grad`) | | | |

CFAR's τ and queue are not saved in the checkpoints; for this audit they were re-warmed on 20 train batches (no grad).

## Side findings (inputs for TASK-105 / TASK-106)
1. **Boundary and region gradients fight each other.** Cosine between the λ-weighted gradients of the boundary
   term and the region Dice term: mean **−0.72** (range −0.53 … −0.91 over 12 batches). Boundary vs presence:
   −0.30. The region-only arm has no such conflict (region vs presence +0.04). This is the training-time signature
   of the trade-off: the boundary term pulls response toward the 2-px ring (half outside, see TASK-101) while Dice
   pulls it into the interior.
2. **WARDEN's terms partly cancel too**: SNR vs CFAR −0.40, SNR vs presence −0.29; CFAR is nearly parallel to
   presence (+0.71), i.e. CFAR mostly acts as a second presence loss.
3. **Presence logits are high on clearly absent parts.** Mean presence logit (seed 0): present 4.8 / 4.5 / 5.3,
   same-class absent 0.27 / 1.10 / 0.33, other-class absent 0.51 / 0.40 / −0.09 (region-only / part-boundary /
   WARDEN). For the region-only arm **69 % of other-class absent pairs** (e.g. "wheels" on a dog) still have a
   positive logit. Cause visible in the λ table: the step-0 gradient calibration gives presence BCE a tiny weight
   (λ ≈ 0.09–0.10 vs region 3.8–5.0, boundary ≈ 41), so the absolute level of the presence score is barely trained;
   AP (a ranking metric) is less affected than a fixed-threshold FPR. Relevant to the high FPR@95 (TASK-106).
4. CE's gradient on the concept layer is small (norm 0.24–0.27) and orthogonal to every auxiliary term
   (|cos| ≤ 0.005); at the end of training the concept layer is shaped almost entirely by the auxiliary terms.
