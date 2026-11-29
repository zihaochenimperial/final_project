# TASK-101 · Where does the part-boundary arm's target actually lie?

Evidence: `results/audit/D0_targets.csv` (3677 part instances = every present part with a mask in val),
`results/audit/D0_targets_summary.json`, figures `docs/audit/figs_local/targets_{image,cells,upsampled}.png`
(30 stratified val images). Script: `scripts/audit/targets.py` (uses the real training path, unchanged).

## Verdict: **symmetric band, half inside / half outside** (not an inner band)

The PLAN_v3 R1 concern came from a name clash: the v2 plan's region "B = {−r < φ ≤ 0}" is the *inner band used by
WARDEN's optional flux term* (`src/warden/data/dataset.py:123`, `out["B"]`), not the target of the part-boundary arm.

## Code path (what was trained)
| step | code | what it does |
|---|---|---|
| target built | `src/warden/data/dataset.py:117` → `src/warden/data/regions.py:56-63` | `contour = |φ| ≤ 1 px` at 224×224, φ = signed Euclidean distance (inside −d_in ≤ −1, outside +d_out ≥ +1; φ is never 0) |
| target used | `src/warden/losses/boundary.py:58` | arm B passes that band unchanged; only parts that are present **and** have a mask get a target |
| comparison | `src/warden/losses/boundary.py:91` | the 14×14 concept map Z̄ is bilinearly upsampled to 224 and passed through a sigmoid |
| loss | `src/warden/losses/boundary.py:15-23` | HED class-balanced BCE: positives weighted β = (#neg / #all) ≈ 0.992, every other pixel of the image is a negative with weight 1 − β ≈ 0.008 |

## Numbers (val, all 3677 instances)
| quantity | value |
|---|---|
| positive pixels with φ = −1 (innermost ring, inside part) | **48.7 %** |
| positive pixels with φ = 0 | 0 % (φ is never 0) |
| positive pixels with φ = +1 (outermost ring, outside part) | **51.3 %** |
| φ values that ever carry a positive | {−1, +1} only |
| share of the *negative* pixels that lie inside the part | 3.2 % (weight per pixel 0.008 vs 0.992 for positives → interior negatives ≈ 3 % of the positive weight) |
| share of the target's mass that falls in feature cells that are ≥ 50 % part | **30 %** |

Per part the inside/outside split is 48–49 % / 51–52 % for all nine parts; the cell-level share ranges from 23 %
(colored-eyes) to 39 % (wings) — see `D0_targets_summary.json → per_part`.

## What this means (one sentence each)
1. The pixel-level target is symmetric about the boundary, so the "half of the supervision sits outside the part"
   reading of the pilot **stands**; the "IBS(d=0) = arm B" question is answered: **they are not the same** —
   IBS(0) per PLAN_v3 §4.2 (`I_0 ∩ M`) keeps only the φ = −1 ring, arm B also has the φ = +1 ring.
2. At the resolution the concept map actually lives on (stride 16), **70 % of the boundary target's mass lands in
   cells that are mostly background**, because a 2-px ring cuts through 16-px cells. Matching it through bilinear
   upsampling requires response in those cells — a direct, geometry-only route to the higher leakage seen in the
   pilot (to be tested against the energy decomposition in TASK-103 and the radial profiles in TASK-105).
3. The boundary loss also puts a small negative weight on the part interior (≈ 3 % of the positive weight); its
   effect on interior energy is measured in TASK-103 rather than assumed.

## Figures (local only — contain RIVAL10 images/annotations; licence forbids redistribution, so not in git)
- `docs/audit/figs_local/targets_image.png` – target on the image (green inside / magenta outside, blue interior,
  yellow guard 0–16 px, red SL annulus 16–32 px). At dpi 70 the 2-px ring is thin; the CSV is the authoritative record.
- `docs/audit/figs_local/targets_cells.png` – the same target as cell occupancy over the part occupancy.
- `docs/audit/figs_local/targets_upsampled.png` – cell occupancy of the target upsampled back to 224 (what a 14×14 map can express).
