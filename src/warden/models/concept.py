"""ConceptNet: ResNet (stride 16) + 3x3 concept layer (P parts x m filters + free filters).

Outputs (dict):
  Z      (B, P, m, H, W)  pre-activation concept responses (BN output) for the part filters
  Zbar   (B, P, H, W)     per-pixel max over the m filters
  presence (B, P)         LSE pooling of Zbar: (1/r) log mean_u exp(r Zbar)
  logits (B, n_classes)   linear head on GAP(ReLU(all channels)) (or concept channels only, cbm=True)
  feat   (B, C_in, H, W)  backbone features (for PPC-port / probes)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _backbone(name: str, pretrained: bool, output_stride: int):
    import timm

    m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(4,),
                          output_stride=output_stride)
    return m, m.feature_info.channels()[-1]


class ConceptNet(nn.Module):
    def __init__(self, backbone="resnet50", pretrained=True, n_parts=9, m=4, channels=512,
                 n_classes=10, lse_r=5.0, output_stride=16, concept_layer=True, cbm=False,
                 presence_head="lse", presence_prior=None, presence_calibrator=False):
        super().__init__()
        self.backbone, c_in = _backbone(backbone, pretrained, output_stride)
        self.P, self.m, self.r = n_parts, m, lse_r
        self.concept_layer = concept_layer
        self.cbm = cbm
        if concept_layer:
            if 4 * n_parts > channels:
                raise ValueError("too many parts for the channel budget")
            self.concept = nn.Sequential(nn.Conv2d(c_in, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
            head_in = n_parts * m if cbm else channels
        else:
            self.concept = None
            head_in = c_in
        self.head = nn.Linear(head_in, n_classes)
        self.c_in = c_in
        # ADR-024/026: "bias" (Screening): presence logit = LSE_p(Zbar) + b_p; "affine": exp(t_p) * LSE_p + b_p (tried
        # first; the temperature collapsed to 0.2-0.4 and weakened the gradient into the concept map, AP dropped);
        # "lse" = the pilot head (no extra parameters), kept so pilot checkpoints still load. Concept map unchanged.
        if presence_head not in ("lse", "affine", "bias"):
            raise ValueError(presence_head)
        self.presence_head = presence_head if concept_layer else "lse"
        if self.presence_head in ("affine", "bias"):
            prior = torch.full((n_parts,), 0.2) if presence_prior is None else torch.as_tensor(presence_prior, dtype=torch.float32)
            prior = prior.clamp(1e-3, 1 - 1e-3)
            self.presence_bias = nn.Parameter(torch.log(prior / (1 - prior)))     # init: train log-odds
        if self.presence_head == "affine":
            self.presence_logtemp = nn.Parameter(torch.zeros(n_parts))
        # ADR-027 (G1): separate calibrator on a STOP-GRADIENT copy of the presence logit; trains only its own 2P
        # parameters, so the concept map and the trained presence logit are exactly as in the pilot head.
        self.presence_calibrator = bool(presence_calibrator) and concept_layer
        if self.presence_calibrator:
            prior = torch.full((n_parts,), 0.2) if presence_prior is None else torch.as_tensor(presence_prior, dtype=torch.float32)
            prior = prior.clamp(1e-3, 1 - 1e-3)
            self.cal_logtemp = nn.Parameter(torch.zeros(n_parts))
            self.cal_bias = nn.Parameter(torch.log(prior / (1 - prior)))

    def param_groups(self, lr_backbone, lr_head):
        head = [p for n, p in self.named_parameters() if not n.startswith("backbone.")]
        return [{"params": self.backbone.parameters(), "lr": lr_backbone}, {"params": head, "lr": lr_head}]

    @torch.no_grad()
    def init_from_templates(self, templates: torch.Tensor, noise: float = 1e-3):
        """MF / Fisher init: centre tap of every filter of part p := templates[p] (shape P x C_in)."""
        w = self.concept[0].weight
        P, m = self.P, self.m
        w[: P * m].normal_(0, noise)
        t = templates / templates.norm(dim=1, keepdim=True).clamp_min(1e-8)
        w[: P * m, :, 1, 1] += t.repeat_interleave(m, 0)

    def forward(self, x):
        feat = self.backbone(x)[-1]
        if self.concept is None:
            return {"logits": self.head(feat.mean((2, 3))), "feat": feat}
        a = self.concept(feat)
        B, _, H, W = a.shape
        Z = a[:, : self.P * self.m].reshape(B, self.P, self.m, H, W)
        Zbar = Z.amax(2)
        presence = (torch.logsumexp(self.r * Zbar.flatten(2), -1) - math.log(H * W)) / self.r
        if self.presence_head == "affine":
            presence = presence * self.presence_logtemp.exp() + self.presence_bias
        elif self.presence_head == "bias":
            presence = presence + self.presence_bias
        h = F.relu(a[:, : self.P * self.m] if self.cbm else a)
        out = {"Z": Z, "Zbar": Zbar, "presence": presence, "logits": self.head(h.mean((2, 3))), "feat": feat, "act": a}
        if self.presence_calibrator:
            out["presence_cal"] = presence.detach() * self.cal_logtemp.exp() + self.cal_bias
        return out


def build_model(cfg_model: dict, arm: dict, n_parts: int, concept_cfg: dict, n_classes=10):
    return ConceptNet(
        backbone=cfg_model["timm_name"], pretrained=cfg_model.get("pretrained", True),
        n_parts=n_parts, m=concept_cfg.get("filters_per_part", 4), channels=concept_cfg.get("channels", 512),
        n_classes=n_classes, lse_r=concept_cfg.get("lse_r", 5.0), output_stride=cfg_model.get("output_stride", 16),
        concept_layer=arm.get("concept_layer", True), cbm=concept_cfg.get("cbm", False),
        presence_head=concept_cfg.get("presence_head", "lse"), presence_prior=concept_cfg.get("presence_prior"),
        presence_calibrator=concept_cfg.get("presence_calibrator", False))
