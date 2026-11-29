# TASK-106 · Same-class absence: full ROC and the blind label audit

Evidence: `results/audit/absence_roc.csv` (per run × part), `results/audit/absence_roc_curves.csv` (≤ 101 points per
curve), `results/audit/absence_blind_sheet.csv` (the sheet to fill). Script: `scripts/audit/absence_audit.py`.
Population = eval-v1's: positives = present pairs, negatives = same-class absent pairs, val, threshold at TPR 95 %
taken on val positives (reproduces the pilot FPR@95 exactly, e.g. region-only seed 0: 0.855).

## 1. The high FPR@95 is not just a hard operating point — within-class separation itself is weak
Macro over the 9 parts:

| run | AUROC | FPR @ TPR 80 % | FPR @ 90 % | FPR @ 95 % | actual TPR at threshold |
|---|---|---|---|---|---|
| region-only s0 / s1 | 0.720 / 0.716 | 0.49 / 0.50 | 0.71 / 0.73 | 0.86 / 0.86 | 0.951 |
| part-boundary s0 / s1 | 0.744 / 0.740 | 0.41 / 0.42 | 0.61 / 0.64 | 0.78 / 0.80 | 0.951 |
| WARDEN s0 / s1 | 0.726 / 0.724 | 0.47 / 0.48 | 0.71 / 0.71 | 0.85 / 0.86 | 0.951 |

Per part (region-only seed 0): AUROC ranges from **0.58 (long-snout, tail)** to 0.87 (wheels); same-class negatives
per part 31 (mane) – 596 (tail); positives 157–787. Even at TPR 80 % half of the same-class absent images still fire.
Two readings remain open and are what the human audit decides:
(a) the task is intrinsically hard (an absent tail on a horse still shows the horse's rear and context — D3 showed
every model uses the 4–32 px surroundings), or (b) many "absent" labels are wrong (part visible but not annotated, or
occluded but counted as absent).

## 2. Blind audit sheet — 🧑 needs your labels
- 100 same-class absent (image, part) pairs: 50 drawn from the **high-score tail** (mean z-scored presence logit over
  the six pilot runs, top third of each part) and 50 **at random**, both stratified by part in proportion to how
  many same-class absent pairs each part has (tail 16, text 11, colored-eyes 11, long-snout 3, wheels 3, horns 2,
  ears 2, wings 1, mane 1 per group). Order shuffled; no scores or group shown.
- **Open on this computer:** `results/audit/local/absence_blind/index.html` (images are local only — licence).
- **Fill:** `results/audit/absence_blind_sheet.csv`, column `label` ∈ {`visible`, `occluded`, `absent`, `unclear`},
  optional `note`. Do not open `results/audit/local/absence_blind/key.json` (it says which items are high-score).
- After labelling, the analysis is: share of `visible` (= missed annotation) in the high-score vs random group. If the
  high-score group is mostly `visible`/`occluded`, FPR@95 measures label noise and the main table should use the audited
  subset plus the cross-class and counterfactual-occlusion versions (EVAL_V2_SPEC §4).
