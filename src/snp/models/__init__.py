"""Concept-filter model (EXPERIMENT_PLAN §5.1). Implemented in TASK-006 (needs the `train` extra).

Spec: ResNet-50/18 (timm), layer4 dilated -> stride 16; 3x3 conv C_in->512 + BN + ReLU;
P parts x m=4 concept filters + K_f = 512-4P free filters; presence logit = LSE_r=5 over
the per-pixel max of the m maps; GAP + linear(10) head; CBM variant for dependence diagnostics.
"""
