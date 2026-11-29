"""Losses for every arm (EXPERIMENT_PLAN §5.3 / §6.1). All geometry comes from the dataset
(warden.data.regions), so every arm shares one definition of I / O_{g,r} / B.

build_losses(arm) -> dict name -> loss module; each module is called as loss(out, batch) -> scalar.
"""
from .boundary import HEDContour  # noqa: F401
from .controls import AnnulusOnly, KervadecSDF, PPCPort  # noqa: F401
from .ibs import AnnulusNegBCE, LeakageEnergy, MeanPresenceBCE  # noqa: F401
from .region import DiceRegion, PresenceBCE  # noqa: F401
from .warden import CFAR, Flux, SNR  # noqa: F401


def build_losses(arm: dict, n_parts: int) -> dict:
    L = {}
    if not arm.get("concept_layer", True):
        return L
    if arm.get("region", True):
        L["region"] = DiceRegion()
    if arm.get("presence", True):
        L["presence"] = PresenceBCE()
    b = arm.get("boundary")
    if b:
        L["boundary"] = HEDContour(target=b["target"], interior=b.get("interior", "negative"))
    if arm.get("snr", {}).get("enabled"):
        L["snr"] = SNR(n_parts, ema=arm["snr"].get("ema", 0.9), qweight=arm["snr"].get("qweight", True))
    if arm.get("cfar", {}).get("enabled"):
        c = arm["cfar"]
        L["cfar"] = CFAR(n_parts, alpha=c.get("alpha", 0.05), temperature=c.get("temperature", 1.0),
                         queue=c.get("memory_queue", 1024))
    if arm.get("flux", {}).get("enabled"):
        L["flux"] = Flux()
    if arm.get("annulus_only", {}).get("enabled"):
        L["annulus_only"] = AnnulusOnly()
    if arm.get("sdf"):
        L["sdf"] = KervadecSDF()
    if (arm.get("presence_mean") or {}).get("enabled"):
        L["presence_mean"] = MeanPresenceBCE()
    if (arm.get("annulus_neg") or {}).get("enabled"):
        L["annulus_neg"] = AnnulusNegBCE()
    if (arm.get("leakage_energy") or {}).get("enabled"):
        L["leakage_energy"] = LeakageEnergy()
    if arm.get("ppc"):
        p = arm["ppc"]
        L["ppc"] = PPCPort(delta_cells=p.get("delta_cells", 2), temperature=p.get("temperature", 0.1))
    return L
