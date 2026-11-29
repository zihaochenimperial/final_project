# TASK-108 · Inward-shift family: implementation and which shifts are distinguishable

Code (no training): `src/warden/data/regions.py` (`inward_band`, `misplaced_contour`, `eroded_mask`),
`src/warden/data/dataset.py` + `src/warden/engine.py::_plan_v3_targets` (options are off by default — existing arms'
items are unchanged, tested), `src/warden/losses/ibs.py` (annulus-negative BCE, leakage-energy term),
`src/warden/losses/boundary.py` (accepts the new target kinds; same class-balanced BCE as the part-boundary arm),
`src/warden/losses/region.py` (eroded region target). Arms: `conf/arm/{ibs_shift, ibs_neg, ibs_le, ibs_full, erode, c_prime}.yaml`
(only arm fields; `scripts/fairness_check.py` PASS). Tests: `tests/test_ibs_targets.py` (15 PASS). Each new arm ran 5
steps end-to-end with every term calibrated to 0.30 (engineering smoke only, nothing kept).
Evidence for the numbers below: `results/audit/IBS_targets.json` (1501 val part instances, no model involved).
Script: `scripts/audit/ibs_targets.py`.

## Definitions as implemented
| arm | target / change vs part-boundary arm |
|---|---|
| ibs_shift | positive band I_d = {−d − 1 ≤ φ ≤ −d + 1} ∩ M (w = 2 px); everything else identical. Grid via `arm.boundary.shift_px=<d>` (default 4 = placeholder until d* is chosen) |
| ibs_neg | + BCE pushing the upsampled map to 0 on the pixel annulus 16 < φ ≤ 32 (= the SL annulus) |
| ibs_le | + Σ_O ReLU(z) / Σ_{M∪O} ReLU(z) on the same annulus — **optimises the evaluated quantity directly** |
| ibs_full | both |
| erode | no boundary term; region Dice target = occupancy of the mask eroded by d (= 4) |
| c_prime | the part-boundary target translated 16 px (one cell); direction per (image, part) fixed by hash |

IBS(0) is **not** the part-boundary arm: it equals that arm's ring minus its outside half (test
`test_d0_is_the_inner_half_of_the_part_boundary_target`), consistent with TASK-101.

## Where does a learnable target actually sit? (the key geometric result)
The loss compares sigmoid(upsampled 14×14 map) with a 224-px target, so what the model can match is the target's
projection onto bilinearly upsampled 14×14 maps. Mean signed distance of that projected mass:

| target | mean φ of expressible mass | positives (px) | instances with an empty band |
|---|---|---|---|
| part-boundary arm (\|φ\| ≤ 1) | **+3.4 px (outside)** | 381 | 0 % |
| inward shift d = 0 | +3.1 px (outside) | 187 | 0 % |
| d = 2 | +2.5 px | 535 | 0 % |
| d = 4 | +1.2 px | 372 | 3 % |
| d = 8 | −2.3 px (inside) | 223 | **28 %** |
| d = 12 | −6.5 px | 128 | **53 %** |
| d = 16 | −10.3 px | 74 | **69 %** |

**The +3.4 px of the part-boundary target matches the +3–4 px outward edge shift measured on the trained models
(`docs/audit/D1-D5.md`, D1)** — a geometry-only prediction of the pilot's leakage, made from the target alone.
It also says the shift needed to put the learnable mass inside the part is **≈ 5–8 px**, not 0–2 px.

## Is the planned grid distinguishable at stride 16?
Consecutive steps (pairs where both bands are non-empty): median L1 between normalised cell occupancies, and median
cosine between the expressible projections (1 = indistinguishable to a 14×14 map).

| step | occupancy L1 | expressible cosine | verdict |
|---|---|---|---|
| 0 → 2 px | 0.15 (24 % of pairs < 0.1) | **0.992** | **collapsed** |
| 2 → 4 px | 0.39 | 0.955 | weakly distinct |
| 0 → 4 px | 0.52 | 0.913 | distinct |
| 4 → 8 px | 0.69 | 0.863 | distinct |
| 8 → 12 px | 0.73 | 0.845 | distinct (but 53 % empty at 12) |
| 8 → 16 px | 1.32 | 0.534 | distinct (but 69 % empty at 16) |

The primary grid {0, 2, 4, 8} collapses at its first step; the pre-registered fallback {0, 4, 8, 16} is distinct
everywhere but at 16 px two thirds of the part instances get **no** boundary term (their interior is thinner than
17 px), so d = 16 would mostly measure "boundary supervision on large parts only".

## Other checks
- Misplaced contour vs part-boundary target: positive pixels 381.27 vs 381.30 (aggregate difference 0.007 %, no
  instance > 5 %); 24 % of the misplaced pixels still fall inside the true part and 7 % on the true contour (to be
  reported with the result, PLAN_v3 R11). The generic-edge arm is matched by construction (top-k with k = #contour pixels).
- Band pixel counts vary with d (187 / 535 / 372 / 223 px) because w = 2 px on a Euclidean distance map catches 1 ring
  at d = 0 (only φ = −1 lies in [−1, 1] ∩ M) and ~2–3 rings deeper inside. The class-balanced BCE re-weights positives to
  ≈ the same total per image, which limits but does not remove this confound.

## Recommendation (🧑 decides; PLAN_v3 pre-registers only {0,2,4,8} → {0,4,8,16})
1. Use the **fallback grid {0, 4, 8, 16}** as pre-registered, since the primary grid collapses — **or**, preferably,
   {0, 4, 8} plus a **clipped shift** d_eff = min(d, depth − 1) so that thin parts keep a band (an amendment that needs
   an ADR). The geometry above predicts the leakage fix needs d ≈ 5–8 px.
2. Keep the class-balanced weighting; report per-d pixel counts and empty-band shares with every result.
