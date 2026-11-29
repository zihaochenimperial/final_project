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
