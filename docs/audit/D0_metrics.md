# TASK-103 · Eval-v1 implementation audit and energy decomposition

Evidence: `results/audit/D0_metrics_synthetic.json` (synthetic tests, σ_up, normalisation check),
`results/audit/D0_energy.csv` (per image × part × run), `results/audit/D0_energy_summary.json`.
Script: `scripts/audit/metrics_audit.py` (calls the frozen `warden.eval.metrics` and `warden.data.regions` functions;
nothing in eval-v1 was modified).

## 1. Metric checks — all PASS, no bug found
| check | result | value |
|---|---|---|
| SL, half-plane, pixel-exact response | PASS | 0.000 (expected 0) |
| SL, half-plane, uniform response | PASS | 0.125 (expected 16/128) |
| SL, disk r = 40, uniform response | PASS | 0.5618 (expected ring/(disk + ring) = 0.5614, pixel vs continuous area) |
| SL, 4-px strip, uniform | PASS | 0.8889 (expected 32/36) |
| SL, disk touching the image border | PASS | annulus is counted only inside the image (by definition) |
| SL + Energy-in-Mask **through the real readout** (cell map → bilinear upsample) | PASS | SL 0 (the bilinear ramp ends at x = 119.5, the SL annulus starts at x = 128); EIM 0.98214 = closed form |
| ARR | PASS | 0.5 (expected) |
| LSE presence score: constant map / single peak | PASS | equals closed form to 1e-6 |
| **σ_up of the real upsampling chain** | PASS | measured **6.538 px** vs s/√6 = 6.532 px |
| reproduce the pilot's val SL from scratch | PASS | all six runs identical to the pilot JSON to 1e-16 |

**Per-image normalisation (R6): no problem.** `metrics.readout` divides by each image's max, but no metric takes a
max of that normalised map: SL is a ratio (scale-free); the presence score is the LSE of the raw concept map
(`src/warden/models/concept.py:67`); ARR and the conformal score use the raw max of Z̄ (`src/warden/final.py:84,91`);
pointing game / MPPO are argmax or rank based.

## 2. Why does leakage rise with boundary supervision? → **more energy outside, not less inside**
Leakage = E_O / (E_M + E_O). Energies are those of the eval readout (each image scaled to its own peak), compared
**paired** on the same (image, part) between the part-boundary run and the region-only run of the same seed:

| | seed 0 | seed 1 |
|---|---|---|
| pairs | 3038 | 2926 |
| mean paired ΔSL | +0.048 | +0.033 |
| E_O (SL annulus 16–32 px) ratio, boundary / region-only | **×2.09** | **×1.94** |
| pairs where E_O went up | **94 %** | **94 %** |
| E_M (inside the part) ratio | ×1.25 | ×1.20 |
| pairs where E_M went down | 5 % | 7 % |
| median Δlog E_G (guard 0–16 px) | +0.47 | +0.41 |

So R2's alternative ("leakage rises only because the interior gets weaker") is **rejected**: the interior response
also rises by ~20–25 %, but the response in the ring 16–32 px outside the part roughly **doubles**, in almost every
image. The response spreads outward through the guard band into the annulus — consistent with TASK-101 (70 % of the
boundary target's mass sits in mostly-background cells).

Per-area mean energy (relative to image peak), seed 0: inside 0.29 → 0.39, guard 0.084 → 0.142, annulus 0.010 →
0.022, far 0.0018 → 0.0036 (region-only → part-boundary); the whole radial profile is lifted and widened.

**WARDEN vs region-only** (same pairing): mean ΔSL −0.005 / +0.001; E_M ×1.08 / ×1.09, E_O ×1.00 / ×1.11 — small,
mixed changes, matching the pilot's "no effect on leakage".

Note: the per-pair mean ΔSL (+0.048 / +0.033) is smaller than the pilot's macro ΔSL (+0.077 / +0.059) because the
pilot averages per part first, which gives small, rarer parts more weight.
