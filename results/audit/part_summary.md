| part | same-class groups (train prev. ≥ 5%) | n_present (train) | median s_p @16 | median η | median κ | vertex dens. | median q | multi-comp % | calib absent (same-class) | label/mask mismatch | G0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long-snout | dog, equine, deer | 4122 | 1.80 | 1.00 | 4.73 | 0.087 | 0.870 | 22.9 | 126 | 0/0 | ✅ |
| wings | plane, bird | 3033 | 2.98 | 0.93 | 6.61 | 0.061 | 0.897 | 38.4 | 43 | 0/0 | ✅ |
| wheels | truck, car, plane | 4125 | 2.57 | 1.00 | 6.96 | 0.097 | 0.868 | 92.0 | 102 | 0/0 | ✅ |
| text | truck, car, plane, ship | 3422 | 1.53 | 1.00 | 6.18 | 0.096 | 0.790 | 62.6 | 391 | 0/0 | ✅ |
| horns | deer | 1273 | 1.89 | 1.00 | 8.58 | 0.088 | 0.798 | 42.0 | 45 | 0/0 | ✅ |
| floppy-ears | dog | 1623 | 2.67 | 0.96 | 7.21 | 0.074 | 0.878 | 69.7 | 12 | 0/0 | ❌ |
| ears | cat, dog, equine, deer | 6400 | 1.85 | 1.00 | 6.75 | 0.097 | 0.833 | 74.3 | 56 | 0/0 | ✅ |
| colored-eyes | cat, dog, frog | 2067 | 1.32 | 1.00 | 6.06 | 0.120 | 0.803 | 76.3 | 377 | 0/0 | ✅ |
| tail | cat, dog, equine, deer, bird | 3522 | 1.73 | 1.00 | 5.94 | 0.079 | 0.838 | 21.1 | 632 | 0/0 | ✅ |
| mane | equine | 1420 | 2.25 | 1.00 | 6.97 | 0.083 | 0.860 | 38.2 | 52 | 0/0 | ✅ |
| beak | bird | 1645 | 0.83 | 1.00 | 4.53 | 0.125 | 0.754 | 11.2 | 10 | 0/0 | ❌ |

G0 (alpha=0.05, need n ≥ 19 same-class absent in calib and median s_p ≥ 1): **9 parts pass** (need ≥ 6, target 8) → **PASS**
