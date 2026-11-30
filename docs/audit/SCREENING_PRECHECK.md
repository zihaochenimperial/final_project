# Screening precheck (2026-11-29) — stops here until "开跑"

Branch `screening/precheck`. Nothing was trained (5-step engineering smokes only). All decisions below are
**drafts in `DECISIONS.md` (ADR-016 … ADR-021) awaiting the user's own signature** — the attempt to mark ADR-016 as
signed on the user's behalf was refused by the session's permission system, so no ADR is in force yet.

## 1. Final arm table (Screening Gate, R18, development seeds 0–2)
| # | arm (config) | what it is | status |
|---|---|---|---|
| 1 | `a` | region-only baseline | existing |
| 2 | `a_budget` | region-only + mean-pooled presence BCE (no spatial information) → same number of auxiliary units as the boundary arm | new (ADR-017) |
| 3 | `b` | part contour \|φ\| ≤ 1, interior = negatives (pilot arm) | existing |
| 4 | `b_ignore_interior` | same contour, interior ignored | new (ADR-017) |
| 5 | `c` | generic PiDiNet edges, pixel count matched to `b` | existing |
| 6 | `c_prime` | `b`'s contour shifted 16 px (count matched: 0.007 % aggregate; 24 % of it still inside the part) | TASK-108 |
| 7–10 | `ibs_shift` d ∈ {0, 4, 6, 8} | inward band, interior negatives, thickness clipping | TASK-108 + ADR-019 |
| 11 | `ibs_ignore_interior` d = 6 | inward band, interior ignored (4th cell of the 2×2) | new — **needs confirmation**; the 2×2 is incomplete without it |

2×2 (band position × interior): straddling / negatives = `b`; straddling / ignored = `b_ignore_interior`;
inward / negatives = `ibs_shift`; inward / ignored = `ibs_ignore_interior`. All configs pass `scripts/fairness_check.py`;
tests `tests/test_ibs_targets.py` and the full suite pass.

## 2. Shift grid
**{0, 4, 6, 8} px with thickness clipping** d_eff = min(d, max(depth − 1, 0)) (`results/audit/IBS_d_grid_6px.json`).
| d | instances clipped | empty without clipping | mean positive px |
|---|---|---|---|
| 0 | 0 % | 0 % | 187 |
| 4 | 13 % | 3 % | 381 |
| 6 | 28 % | 13 % | 319 |
| 8 | 41 % | 28 % | 255 |
Distinguishability (criterion fixed before computing: median L1 ≥ 0.25 and ≤ 10 % of instances with L1 < 0.1):
passes for 0→4, 4→6, 6→8 on instances where neither shift is clipped; fails on all instances for **every** step above
4 px including 4→8, because clipped thin parts get identical targets. 4↔6 is weak (expressible cosine 0.97).
→ **Please confirm the scope**; with the all-instances scope the grid becomes {0, 4, 8} + clipping (config-only change).

## 3. Search scheme (ADR-020 draft)
Shared auxiliary scale s ∈ {0.5, 1, 2} on seed 0 for every arm; pick, among levels with top-1 ≥ region-only (s = 1,
seed 0) − 0.5 pp, the highest val AP (ties → closest to 1); keep all three; the chosen seed-0 run is reused; seeds 1–2
added at the chosen level. Learning rate and weight decay at defaults.

## 4. GPU estimate (measured 0.53–0.61 h per 30-epoch R18 run on this laptop)
| block | runs | GPU·h |
|---|---|---|
| search: 11 arms × 3 levels (seed 0) | 33 | ≈ 19.6 |
| final: 11 arms × seeds 1, 2 | 22 | ≈ 13.1 |
| eval-v2 inference incl. 3 occlusion conditions (after unlock) | 33 checkpoints | ≈ 1.5 |
| **total** | 55 | **≈ 34 (≤ 40 budget)** |
Without arm 11: ≈ 31 h. Wall clock ≈ 1.5 days if run back to back; every run resumes from its last epoch and appears in
TensorBoard (http://localhost:6006).

## 5. Presence head (decision 4) — `docs/audit/PRESENCE_HEAD.md`
Presence BCE is 2–6 % of the actual update direction (λ_P ≈ 0.1 from the step-0 calibration); its raw loss plateaus at
≈ 1.1 after ~1000 steps — worse than predicting each part's base rate (≈ 0.49); mean predicted probability 0.62 vs
observed 0.19 (ECE 0.38–0.50). Cause: the presence logit is the LSE of the concept map with no offset, and Dice pushes
that map to large positive values. **ADR-021 draft**: recommended F2 = one learnable bias per part (+9 parameters, all
arms), initialised at the train log-odds, keeping the step-0 calibration. **Must be decided before the first Screening
run** because it changes every arm.

## 6. Open points for the chat side
1. Confirm arm 11 (`ibs_ignore_interior`, d = 6) — needed to complete the 2×2.
2. Confirm the distinguishability scope (keep {0, 4, 6, 8} or switch to {0, 4, 8}).
3. Choose ADR-021 option (F1 / F2 / F3 / none).
4. Note: the Screening Gate verdict needs eval-v2 (area-matched occlusion, `docs/audit/EVAL_V2_SPEC.md` §4.3); training can
   start before, judging cannot.

## 7. Steps only the user can do
1. **Sign ADR-016 … ADR-020 (and decide/sign ADR-021) in `DECISIONS.md`** — the agent may not mark them as signed.
2. Create `.unlock/EVAL` so the metric-auditor can implement eval-v2 (§4.3 occlusion is required for the Screening verdict).
3. Label the 100-item blind sheet (`results/audit/absence_blind_sheet.csv`; images in
   `results/audit/local/absence_blind/index.html` on this computer).
4. Paste ANCHOR §1 (advisor's original text); upload PREREG at tag `prereg-v1` to OSF.
5. Any test-set access (`scripts/final_eval.py`).

## 8. "Worth doing?" checks before Screening (chat-side request, 2026-11-29) — **stopped at F1/F2 per the rule**
Rule given: stop and report if F1 share < 50 % or F2 retention < 60 %; F3 only recorded. Inference / geometry only.

### F1 — predicted leakage ceiling: **the predictor fails its own validation → not evaluable**
Method as requested (`scripts/audit/precheck_f1f2.py`, `results/audit/precheck_F1.json`): Gaussian kernel with the
per-part σ_b fitted on the region-only pilot models (D1), rasterised targets convolved with it, eval-v1 SL. Validation
without any fitting — predict the region-only arm's own SL from "mask ⊗ kernel":
| part | σ_b (px) | predicted SL | measured SL |
|---|---|---|---|
| long-snout | 11.0 | 0.208 | 0.079 |
| wings | 7.5 | 0.019 | 0.139 |
| wheels | 4.6 | 0.000 | 0.054 |
| text | 5.8 | 0.006 | 0.170 |
| horns | 3.4 | 0.000 | 0.095 |
| ears | 5.5 | 0.003 | 0.081 |
| colored-eyes | 6.1 | 0.010 | 0.086 |
| tail | 7.0 | 0.029 | 0.276 |
| mane | 8.6 | 0.058 | 0.190 |
Mean absolute error 0.12, rank correlation 0.33; 8 of 9 parts are under-predicted 5–25×. Fitting the boundary-band
weight to reproduce the part-boundary arm's SL saturates at the upper bound (ρ = 100) without reaching it.
**Reading:** blur of the supervised target explains *where the response edge sits* (D1: +3–4 px, predicted +3.4) but not
*how much response lies 16–32 px outside*: the measured leakage is dominated by a broad, low-level response that the
target-⊗-kernel model does not contain (D1 fits show a non-zero floor; D3 showed the models use the surroundings).
The computed "share of parts with predicted SL(d) ≤ A + 0.01" (89 % at every d ≥ 4) is therefore **not a valid
estimate** and must not be used. Possible next step (not done, needs a decision): replace the Gaussian with the
empirical radial response of the region-only models (it includes the tail) — but that predictor is fitted on the same
data it would be checked against, so it can only rank shifts, not certify the ceiling.

### F2 — coverage: **passes at d ≤ 6, fails at d = 8**
`results/audit/precheck_F2.json`. Share whose band stays at the intended shift (not clipped):
| d | instances | images (all present parts kept) | parts with a majority kept |
|---|---|---|---|
| 0 | 100 % | 100 % | 9 / 9 |
| 4 | 87 % | 82 % | 9 / 9 |
| 6 | **71 %** | **61 %** | 9 / 9 |
| 8 | **57 %** | **47 %** | 5 / 9 (text, horns, colored-eyes, tail lost) |
Median part thickness (max inside distance): horns 7.0, text 8.0, colored-eyes 8.4, tail 8.5, mane 9.0, ears 9.5,
long-snout 11.7, wheels 13.0, wings 15.3 px. Against the 60 % rule: d = 6 passes (instances 71 %, images 61 % — just), d = 8 fails.

### F3 — where does the boundary arm's recognition gain come from? (EXPLORATORY: pilot models BEFORE the presence-head fix; audit occlusion, not eval-v2)
`scripts/audit/precheck_f3.py`, `results/audit/F3/{ap.csv, decomposition.json}`. Gain = AP_B − AP_A (macro, val);
L(x) = share of the gain lost under condition x relative to its matched control (reading rule written in
`EVAL_V2_SPEC.md` §4.4 before this was run).
| | seed 0 | seed 1 |
|---|---|---|
| clean gain (AP_B − AP_A) | 0.075 | 0.066 |
| **near ring 0–16 px** occluded: gain left (control) | 0.047 (0.087) → **L = 0.46** | 0.026 (0.075) → **L = 0.65** |
| far ring 16 px–r_b occluded | 0.086 (0.097) → L = 0.11 | 0.076 (0.087) → L = 0.13 |
| context swapped (same-class, part-absent donor) | 0.072 (0.076) → L = 0.05 | 0.061 (0.055) → L = −0.11 |
| part occluded | 0.121 (0.084) → L = −0.44 | 0.089 (0.074) → L = −0.21 |
Reading rule: seed 1 meets "contour/shape evidence" (L_near ≥ 0.5 and ≥ 2 × max(L_far, L_ctx)); seed 0 is just below
0.5 on L_near → "mixed" by the letter of the rule, same direction. **Far surroundings and background explain little of
the gain; the near edge zone explains about half or more.** The boundary arm is also *less* hurt than region-only when the
part itself is hidden (negative L), i.e. it relies less on the part interior. This revises the D3 hint (ring 4–32 px,
not area-matched): the borrowed evidence sits mainly within 16 px of the boundary, not in the wider context.
Prediction recorded for Screening (A + near-ring share × gain): IBS AP ≈ 0.697 (seed 0) / 0.679 (seed 1) vs A 0.662 / 0.636
and B 0.737 / 0.702 — on these pre-fix models.
Caveats: random-placement controls could not be placed for 25 % (near) and 35 % (far) of pairs — mostly large parts —
so the controls lean toward smaller parts; absent images are unchanged under the context conditions; 2 seeds;
models trained with the broken presence head. To be repeated on the Screening models.

### Pending after Screening
Paired-difference SD across development seeds and the minimum detectable effect with 5 confirmation seeds — to be
reported once Screening results exist.
