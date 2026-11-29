# Pilot Audit Gate — report (TASK-109)

Date 2026-11-29 · branch `audit/v3-pilot-audit` · plan `docs/plan/PLAN_v3.md` (ADR-016 draft, **unsigned**).
Scope respected: no new model trained (inference on the six pilot checkpoints; 5-step engineering smokes only), test set
never read, eval-v1 / PREREG / splits / MANIFEST / ANCHOR untouched (`scripts/prereg_guard.py` PASS). GPU used ≈ 0.5 h of
the 6 h budget. Dataset images appear only in local, git-ignored files (RIVAL10 licence).

## Verdict per criterion (PLAN_v3 §11, Pilot Audit Gate "Go" column)

| # | criterion | verdict | evidence |
|---|---|---|---|
| 1 | Know the part-boundary arm's real target | **PASS** | symmetric band \|φ\| ≤ 1 px: 48.7 % inside, 51.3 % outside; 70 % of its mass lies in mostly-background cells — `docs/audit/D0_targets.md`, `results/audit/D0_targets_summary.json` |
| 2 | Arms are fair, or the needed compensation is named | **PASS with two named items** | configs differ only in `arm.*`; same init and same batches per seed; equal tuning (none); no extra gradient on absent images for the boundary arm (exactly 0) — `docs/audit/D0_fairness.md`, `docs/audit/D0_absence.md`. Items: (A) per-term calibration gives the boundary arm 3 auxiliary terms vs 2 → propose a "region-only with matched total auxiliary budget" control; (B) resumed runs saw a different data order → **fixed** in code (per-epoch seeded loader, tested) |
| 3 | Know which spatial change drives the leakage increase | **PASS** | annulus energy ×2.09 / ×1.94, up in 94 % of paired instances; interior energy also up (×1.25 / ×1.20) → it is outward spread, not a weaker interior; response edge shifted +3.9 / +2.8 px with unchanged width σ_b ≈ 7 px — `docs/audit/D0_metrics.md`, `docs/audit/D1-D5.md` (D1) |
| 4 | Evaluation has no bug (or a fix plan) | **PASS** | all synthetic checks match closed forms, σ_up 6.54 px vs 6.53 theory, no max-after-normalisation anywhere, pilot SL reproduced to 1e-16 — `docs/audit/D0_metrics.md`, `results/audit/D0_metrics_synthetic.json` |
| 5 | ≥ 6 parts meet the resolution and annotation-quality requirements | **resolution PASS (9/11); annotation quality PENDING 🧑** | Data Audit Gate (old G0): 9 of 11 local parts pass (`results/audit/g0_verdict.json`, `docs/data_audit.md`) — floppy-ears excluded only for too few same-class absent calib images (12 < 19; would pass at α = 0.1), beak for scale (median s_p 0.83 < 1) and absent count (10). Annotation quality: within-class AUROC only 0.72–0.74 (long-snout and tail 0.58) — whether labels or the task are to blame needs your blind labels (`docs/audit/ABSENCE_AUDIT.md`) |
| 6 | The inward-shift grid is distinguishable on the feature grid | **primary grid FAIL, fallback PASS with a caveat** | 0 → 2 px collapses (expressible cosine 0.992); {0, 4, 8, 16} distinct at every step, but at 16 px 69 % of instances get an empty band — `docs/audit/IBS_TARGETS.md`, `results/audit/IBS_targets.json` |

**Overall: Go is possible once the decisions below are made; no criterion triggers a pivot.** None of the "major
re-plan" triggers fired: the boundary arm's advantage is not a bug or an unfair comparison, and its leakage profile has a
clear structure (an outward edge shift that the target geometry predicts).

## What the audit learned (plain summary)
1. **Why "drawing the contour" leaks:** the 2-px contour target straddles the boundary; at stride 16 a 14×14 map can
   only express it as a blob whose mass sits **+3.4 px outside** the part — and the trained models' response edge moved
   **+3–4 px outward**. Geometry alone predicts the observed shift (`IBS_TARGETS.md`, `D1-D5.md`).
2. **During training the boundary and region terms pull against each other** (gradient cosine −0.72) (`D0_absence.md`).
3. **The recognition gain is real and not a pooling artefact** (same under LSE / max / top-4) and **not** from extra
   supervision on absent images (there is none) (`D1-D5.md` D2, `D0_absence.md`).
4. **New lead:** the boundary-trained model's presence score depends **more on the 4–32 px surroundings than on the part
   itself** (occlusion; not area-matched yet). Recognition gain and leakage may be one mechanism — evidence moving onto
   the part's immediate context. To be tested with an area-matched control (`D1-D5.md` D3).
5. **WARDEN** raised its own training statistic (+18 %) but that cell-level statistic is not what leakage measures; the
   boundary arm raised it more while leaking more (`D1-D5.md` D4).
6. **θ** is already computed in whitened space (identity holds to 5e-16); it predicts nothing reliable with 9 parts (`D1-D5.md` D5).
7. **Presence scores are poorly calibrated** (69 % of other-class absent pairs have a positive logit for region-only):
   the step-0 calibration gives presence BCE λ ≈ 0.1 (`D0_absence.md`).
8. **96 % of RIVAL10 images are ImageNet-train images** seen by the pretrained backbone (all arms equally) (`D0_fairness.md`).

## Decisions needed from you (🧑) before any Screening run
1. **Sign ADR-016** (adopt PLAN_v3, readable gate names) — or ask for changes.
2. **Shift grid**: (a) pre-registered fallback {0, 4, 8, 16} px, or (b) {0, 4, 8} with a clipped shift d_eff = min(d, depth − 1)
   so thin parts keep a band (needs an ADR amendment). Geometry predicts the useful range is ≈ 5–8 px. — `IBS_TARGETS.md`
3. **Search budget**: recommended (c) small grid of the shared auxiliary scale {0.5, 1, 2} on seed 0 = 29 GPU·h total;
   alternatives 14–55 h — `SEARCH_BUDGET.md`.
4. **Add the "region-only with matched total auxiliary budget" control?** (fairness finding A; ≈ 1.8 h).
5. **Label the 100-item blind sheet** (`results/audit/absence_blind_sheet.csv`; images in
   `results/audit/local/absence_blind/index.html` on this computer). This decides whether same-class FPR@95 stays a
   diagnostic or the main table switches to the audited subset.
6. **Unlock eval-v2?** Create `.unlock/EVAL` if you want the metric-auditor to implement `docs/audit/EVAL_V2_SPEC.md`
   (energy decomposition, radial profile, area-matched occlusion, three absence populations).
7. **Part list**: keep the 9 parts of the Data Audit Gate (recommended; floppy-ears could join at α = 0.1).
8. Still open from before: paste ANCHOR §1 (the advisor's original text); upload the PREREG at tag prereg-v1 to OSF.

The audit stops here and waits for your sign-off.
