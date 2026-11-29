# Presence head: gradient share, learning curve, logit distribution (decision 4, 2026-11-29)

Evidence: `results/audit/presence/{grad_share.csv, curves.csv, logits.csv, calibration.csv}`, loss curves
`docs/audit/figs_presence_curves.png`. Script: `scripts/audit/presence_head.py` (six pilot checkpoints, val, read-only).

## 1. Share of presence BCE in the training gradient
At step 0 every term is calibrated to 0.30·‖∇CE‖, so presence's λ is whatever makes that true: λ_P = 0.087–0.101 in all
runs (region 3.8–5.0, boundary ≈ 41). At the end of training (val batches, all trainable parameters):

| run | ‖λ_P ∇presence‖ / ‖total gradient‖ | projection of λ_P ∇presence on the total (terms sum to 1) | share of the summed auxiliary norms |
|---|---|---|---|
| region-only s0 / s1 | 0.22 / 0.15 | **0.06 / 0.03** | 0.19 / 0.14 |
| part-boundary s0 / s1 | 0.20 / 0.14 | **0.05 / 0.03** | 0.10 / 0.08 |
| WARDEN s0 / s1 | 0.12 / 0.09 | **0.04 / 0.02** | 0.09 / 0.07 |

Presence contributes only 2–6 % of the direction the parameters actually move in (concept layer alone: 3–7 %).

## 2. Learning curve
Raw presence BCE (seed 0): 2.38 at step 0 → **1.11 at step 1000 → 1.15 / 1.02 / 0.79 at the end** (region-only /
part-boundary / WARDEN). It plateaus after ~1000 steps at a value **worse than always predicting each part's base rate**
(≈ 0.49 nats for a 19 % positive rate). CE and the region Dice keep improving over the same period.

## 3. Logit distribution and calibration (val, 2111 images × 9 parts)
| run | present: median logit (share > 0) | same-class absent | other-class absent | mean sigmoid vs observed rate | ECE (15 bins) |
|---|---|---|---|---|---|
| region-only s0 | 3.96 (0.78) | −0.09 (0.49) | 0.37 (0.69) | 0.62 vs 0.19 | 0.46 |
| region-only s1 | 4.60 (0.76) | −0.47 (0.43) | 0.68 (0.76) | 0.64 vs 0.19 | 0.50 |
| part-boundary s0 | 4.18 (0.90) | 0.62 (0.65) | 0.24 (0.64) | 0.63 vs 0.19 | 0.45 |
| part-boundary s1 | 4.70 (0.86) | 0.46 (0.58) | 0.55 (0.74) | 0.66 vs 0.19 | 0.49 |
| WARDEN s0 | 4.62 (0.78) | −0.15 (0.48) | −0.16 (0.42) | 0.53 vs 0.19 | 0.38 |
| WARDEN s1 | 5.55 (0.77) | −0.50 (0.45) | 0.10 (0.54) | 0.57 vs 0.19 | 0.42 |

The head is strongly over-confident: about two thirds of clearly absent pairs (e.g. "wheels" on a dog) get a positive
logit, while ≈ 20 % of present pairs get a negative one.

## 4. Diagnosis
- **Weight:** the step-0 calibration measures presence BCE at its *initial* gradient, which is large (loss 2.38 at
  init), so presence gets λ ≈ 0.1 and stays a minor force for the whole run.
- **Structure:** the presence logit is the LSE of the same concept map that Dice pushes to large positive values inside
  parts (`src/warden/models/concept.py:67`), and it has **no offset term**. For absent parts nothing but the weak
  presence BCE pulls the map down, so absent logits sit near or above 0. The head cannot express "low prior" without
  suppressing the concept map that the region and boundary terms are building.
- **What it affects:** AP and same-class FPR@95 are rank-based *within a part*, so a constant per-part offset does not
  change them — but the weak training of the head does (ranking quality). Anything that uses absolute thresholds
  (conformal, logit > 0 decisions) is directly affected.

## 5. Proposed uniform fix → ADR-021 (draft, not applied)
See `DECISIONS.md` ADR-021. Nothing in the code was changed.
