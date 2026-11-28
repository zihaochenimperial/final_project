"""Losses (EXPERIMENT_PLAN §5.3 / §6.1). Implemented by the implementer agent with tests:

TASK-006  region.py   Arm A: Dice on parts present + presence BCE
TASK-007  hed_bce.py  Arm B / C / C2-C4: class-balanced BCE on a contour or edge target
TASK-008  snr.py, cfar.py, flux.py, qweight   SurroundNP
TASK-009  annulus_only.py (C5), sdf.py (D2 Kervadec), ppc.py (D3 PPC-port)

Every loss must reuse snp.data.regions for I / O_{g,r} / B so all arms share one geometry.
"""
