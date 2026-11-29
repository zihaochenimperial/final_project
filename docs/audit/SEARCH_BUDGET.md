# TASK-107 · Search budget for the Screening Gate — decision material (🧑 chooses, then an ADR)

## Measured cost (pilot, RTX 3070 Ti Laptop, R18, 30 epochs, batch 64, AMP, 16 workers)
| run | hours | median epoch |
|---|---|---|
| region-only | 0.53 / 0.56 | 64–66 s |
| part-boundary | 0.61 / 0.59 | 70–71 s |
| WARDEN | 0.61 / 0.58 | 68–72 s |
Source: `epoch_log` / `wall_seconds` in the pilot run JSONs (`vibe/IDEA-005`). Planning value: **0.6 h per full run**
(the new boundary-style arms cost like part-boundary). A ¼-length run costs ≈ 0.17 h (7.5 epochs + ≈ 1 min set-up/val).

## The matrix to be screened (PLAN_v3 Screening Gate)
8 configurations: region-only, part-boundary, generic edge, misplaced contour, inward shift × 4 values of d.
Final training: 8 × 3 development seeds = 24 runs = **14.4 h**. Budget for the whole phase: **≤ 40 GPU·h**.
Fairness rule: every configuration gets the **same** search budget, selection on val only, development seeds only.

| option | search per configuration | search total | + final 24 runs | **total** | fits 40 h? |
|---|---|---|---|---|---|
| (a) 16 full Optuna trials (v2 rule) | 16 × 0.6 = 9.6 h | 76.8 h | 14.4 h | **91 h** | ✗ (2.3×) |
| (b) 16 quarter-length trials, top 4 re-run full | 16 × 0.17 + 4 × 0.6 = 5.1 h | 41 h | 14.4 h | **55 h** | ✗ |
| (b′) 8 quarter-length trials, top 2 re-run full | 8 × 0.17 + 2 × 0.6 = 2.6 h | 20.5 h | 14.4 h | **35 h** | ✓ (5 h spare) |
| (c) small grid on seed 0: shared auxiliary scale ∈ {0.5, 1, 2}, other settings at defaults | 3 × 0.6 = 1.8 h | 14.4 h | 14.4 h | **29 h** | ✓ (11 h spare) |
| (d) no search (defaults, as in the pilot) | 0 | 0 | 14.4 h | **14.4 h** | ✓ |

Notes
- The inward-shift values d are themselves a grid, so (c) gives each d its own scale choice; the region-only arm's
  scale matters too (it scales Dice + presence), so it is searched like the others.
- (b′) keeps learning rate and weight decay in the search (the v2 space: shared auxiliary scale, head learning rate,
  weight decay) but with only 8 cheap trials TPE is close to random search; a ¼-length ranking can differ from the
  full-length ranking, which is why the top 2 are re-run in full.
- (d) is fair (equal budget = 0) and cheapest, but leaves every arm at a scale calibrated only at step 0; the audit found
  presence BCE gets λ ≈ 0.1 from that calibration (`D0_absence.md` side finding 3), so at least the scale should be checked.
- Seeds 3–7 are never used for selection in any option.

## Recommendation
**(c)** — 29 h, leaves 11 h for re-runs and for the "region-only with matched total auxiliary budget" control suggested
by the fairness audit (`D0_fairness.md` finding A), and searches the one knob that the audit showed is poorly set by the
step-0 calibration. Choose (b′) instead if you want learning rate / weight decay searched as well.
