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

## 4.4 Separating contour/shape evidence from context evidence (chat-side refinement, 2026-11-29; spec only)
`occ_ring` (§4.3) removes two things at once: the light/dark contrast at the part's own edge (contour/shape evidence)
and the surroundings further out (context evidence). Three more conditions split them. g = 16 px (the eval-v1 guard).
| condition | edited region (present pair) | matched control (same pair, same edit type) |
|---|---|---|
| (a) `occ_near` | near ring {0 < φ ≤ g}: the edge zone only; part and far surroundings untouched | the near ring translated to a random position (≤ 5 % overlap with M ∪ {φ ≤ g + w_b}, ≥ 95 % in frame), same area, mean fill |
| (b) `occ_far` | far ring {g < φ ≤ r_b}, r_b the smallest radius with area ≥ A; near ring and part untouched | the far ring translated to a random position, same rules, same area |
| (c) `ctx_swap` | every pixel with φ > 0 replaced by the same pixel of a **donor**: a val image of the same class in which this part is labelled absent (deterministic choice by hashing (image id, part)); the part pixels stay | the same compositing with a donor of the same class in which the part is **present**, the donor's own part (dilated by g) filled with the donor's mean colour — same seam and same class context, but the context comes from an image that had the part |
- (c) has no "same-area random position" control because its edited region is the whole complement of the part; the
  matched-donor control equalises the compositing seam and the class context instead, so (c) − control isolates
  "context of an image without the part".
- Absent pairs: for (a)/(b) apply the same edit around a same-area blob placed as in §4.3; for (c) keep the absent image's
  context and paste nothing (the comparison is defined on present pairs' scores against unchanged negatives) — the
  paired logit change on present pairs is reported alongside AP.
- Report per arm and condition: AP, the paired logit change vs clean, the same for the control, and the number of pairs
  ("no placement" / "no donor" counted).

### Summary: every occlusion condition and its control
| condition | edited region | control |
|---|---|---|
| `occ_part` (§4.3) | the part M | `occ_part_rand`: M translated to a random position (same area) |
| `occ_ring` (§4.3) | adjacent ring {0 < φ ≤ r*}, area ≈ A | `occ_ring_rand`: that ring translated to a random position (same area) |
| `occ_random` (§4.3) | a same-area blob away from the part | — (it is itself the generic same-area control) |
| (a) `occ_near` (§4.4) | near ring {0 < φ ≤ g} | `occ_near_rand`: near ring translated, same area |
| (b) `occ_far` (§4.4) | far ring {g < φ ≤ r_b}, area ≈ A | `occ_far_rand`: far ring translated, same area |
| (c) `ctx_swap` (§4.4) | all of φ > 0 replaced from a same-class, part-absent donor | `ctx_swap_ctrl`: same compositing from a same-class, part-present donor with its part (dilated by g) mean-filled — a same-area random control is impossible because the edited region is the whole complement of the part |
Placement rules, absent-pair handling, determinism and reporting are as in §4.3/§4.4; AP is reported for every row.

### Reading rule (written before any result)
Let gain(x) = AP_B(x) − AP_A(x) under condition x (B = part-boundary arm, A = region-only), and gain_ctrl(x) the same under
x's control. The share of the boundary arm's recognition gain lost under x is
L(x) = 1 − gain(x) / gain_ctrl(x)   (computed only if gain_ctrl(x) > 0.01).
- **Borrowed context**: max(L(b), L(c)) ≥ 0.5 and ≥ 2 × L(a).
- **Contour/shape evidence**: L(a) ≥ 0.5 and ≥ 2 × max(L(b), L(c)).
- Otherwise **mixed / undetermined**; report all three L with bootstrap intervals over images (and seeds when available).
The same L is reported for every arm against A (in particular the inward-shift arms), so one can see whether moving the
band inward removes the context-borrowing component.

## 5. Classification dependence
- Mean-ablate the selected part filters vs a control set matched in count and mean activation; report both accuracy (or
  logit) drops and their difference; **no ratio** when the control drop is ≈ 0.

## 6. Statistics hooks
- Every metric exposes per-(image, part) values so the hierarchical bootstrap (seeds × images) recomputes AP / FPR on each
  resample (PLAN_v3 §8). Same-class groups from `results/audit/g0_verdict.json`.

## 7. Golden tests to write with the implementation
Synthetic half-plane / disk / strip / border cases with closed-form E_*, SL, EIM (as in `scripts/audit/metrics_audit.py`),
a unit-impulse σ_up test, ROC on hand-made score lists, and an occlusion test on a synthetic image with a known response.
