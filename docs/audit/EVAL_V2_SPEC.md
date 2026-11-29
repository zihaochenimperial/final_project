# eval-v2 specification — DRAFT (not implemented)

Status: draft from TASK-106 / PLAN_v3 §7.2. **Implementation only after the human creates `.unlock/EVAL`**, by the
metric-auditor, as a new module `src/warden/eval/v2/` with its own golden tests; eval-v1 (`src/warden/eval/metrics.py`,
`conf/eval/protocol_v1.yaml`, tag eval-v1.0) stays byte-identical and keeps being reported side by side.
Audit evidence behind each item is cited.

## 1. Readout and geometry (shared)
- Readout = eval-v1 readout (max over the m filters, ReLU, bilinear upsample align_corners = False, per-image peak
  normalisation). Audited correct: `docs/audit/D0_metrics.md` (σ_up 6.54 px, all synthetic checks PASS).
- Regions in pixels from the signed distance φ (inside < 0): M = φ < 0; guard G = 0 < φ ≤ g; annulus O = g < φ ≤ g + w_o;
  far F = φ > g + w_o. Defaults g = w_o = 16 px (as eval-v1); also report g = 0.

## 2. Localisation
| metric | definition | note |
|---|---|---|
| Energy decomposition | E_M, E_G, E_O, E_F (sums of readout) and per-area means | `D0_metrics.md` §2 showed leakage rises through E_O, not E_M |
| Radial profile | mean readout in 4-px φ bins, −48…+64 px; fitted edge position c and width σ_b | `D1-D5.md` D1: boundary supervision shifts c by +3–4 px |
| Surround Leakage | eval-v1 definition, unchanged | primary, kept |
| Energy-in-Mask | Σ_M A / Σ A | already in eval-v1 metrics.py |
| Boundary F-score | eval-v1 `boundary_f_score`, tol 2 px | report |
| C-IoU family | SL-CBM soft iou and prec_iou per ADR-010; "intersection / predicted area" is named **precision**, not IoU | when top-q binarisation uses the GT area, label it "localisation given the known area" |

## 3. Recognition
- Macro part AP **and** per-part AP; presence score variants on the same checkpoint: LSE (trained), max, top-4 mean
  (`D1-D5.md` D2: the arm gap is not an LSE artefact; keep all three as a robustness row).

## 4. Absence (three populations, reported separately)
1. **Audited same-class absence**: only pairs whose label survived the human audit (`ABSENCE_AUDIT.md`); full ROC/PR,
   threshold at TPR 95 % on val with the **actual** TPR printed, n_pos / n_neg and binomial intervals; FPR at TPR 80 / 90 %.
2. **Cross-class absence**: negatives = images of classes outside the part's same-class group; AUROC / AUPRC with a fixed
   class mixture and a stated positive rate.
3. **Counterfactual occlusion** on present pairs: fill the part (mean colour) vs an **area-matched** region elsewhere and an
   **area-matched ring** around the part; report paired logit changes (`D1-D5.md` D3: the 4–32 px ring matters as much as
   the part; the eval-v1 random control was area-matched to the interior only).
- Within-class FPR@95 (eval-v1) is kept as a diagnostic row (PLAN_v3 §14.2).

## 4.3 Area-matched occlusion and AP under occlusion (ADR-018, draft pending sign-off)
Purpose: separate "recognises the part" from "recognises the part's surroundings" (`D1-D5.md` D3).
For every val (image, part) pair, three occluded versions of the image are scored; fill = the image's per-channel mean
(in normalised space, as in D3). Area A = number of part pixels (φ < 0).
| condition | region filled on a **present** pair | region filled on an **absent** pair |
|---|---|---|
| `occ_part` | the part mask M | a same-area blob (below) |
| `occ_ring` | the adjacent ring {0 < φ ≤ r*}, r* the smallest radius (1-px steps) with ring area ≥ A, clipped to the image | a same-area blob |
| `occ_random` | a same-area blob | a same-area blob |
- **Same-area blob**: the part mask M (for absent pairs: the mask of a present instance of the same part, drawn
  deterministically from val by hashing (image id, part)) translated to a position where ≤ 5 % of it overlaps M ∪ ring
  and ≥ 95 % lies inside the image; up to 50 tries with a seeded generator keyed by (image id, part, condition); if none
  is found the pair is reported as "no placement" and excluded from that condition, with the count reported.
- Absent pairs are occluded too, so positives and negatives are compared under the same kind of image edit.
- Report per condition and per part: AP (macro and per part), mean and paired change of the presence logit vs the clean
  image, and the number of pairs. The Screening Gate primary rule uses **AP under `occ_ring`**; AP under `occ_part` and
  `occ_random` and clean AP are secondary rows.
- Golden tests: synthetic image whose presence score depends only on a known region; ring radius r* and area matching on
  a disk and on a part touching the image border; determinism of the blob placement.

## 5. Classification dependence
- Mean-ablate the selected part filters vs a control set matched in count and mean activation; report both accuracy (or
  logit) drops and their difference; **no ratio** when the control drop is ≈ 0.

## 6. Statistics hooks
- Every metric exposes per-(image, part) values so the hierarchical bootstrap (seeds × images) recomputes AP / FPR on each
  resample (PLAN_v3 §8). Same-class groups from `results/audit/g0_verdict.json`.

## 7. Golden tests to write with the implementation
Synthetic half-plane / disk / strip / border cases with closed-form E_*, SL, EIM (as in `scripts/audit/metrics_audit.py`),
a unit-impulse σ_up test, ROC on hand-made score lists, and an occlusion test on a synthetic image with a known response.
