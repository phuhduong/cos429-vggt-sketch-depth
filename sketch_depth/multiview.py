"""Multi-view (multi-POV) depth from sketches with conventional backbones. No VGGT code is used.

Two ways of handling N sketches of the same object:

* ``independent`` - any single-view ``DepthNet`` (sketch_depth.depth_decoder) applied to each
  view separately. Views never exchange information; this is the baseline that the four
  trained single-view models provide for free.
* ``fused`` - ``MultiViewDepthNet``: the same backbone encodes every view, a small
  transformer alternates *frame* attention (tokens attend within their own view) and
  *global* attention (tokens attend across all views of the object), and the shared
  convolutional depth decoder turns each view's fused tokens back into a depth map. This is
  the VGGT "alternating attention" recipe reduced to two layers over frozen/pretrained
  conventional features, with a learned reference-view embedding marking view 0.

Cross-view consistency is scored with the repository's own ``reprojection_check`` by
warping one view's *predicted* depth into another view with the ground-truth cameras.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_backbone
from .depth_decoder import DepthDecoder
from .geometry import reprojection_check


def sincos_2d(h, w, dim):
    """Fixed 2-D sine/cosine positional embedding (h*w, dim)."""
    if dim % 4:
        raise ValueError("dim must be divisible by 4")
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    out = []
    for coord in (ys.reshape(-1), xs.reshape(-1)):
        ang = coord[:, None] * omega[None]
        out += [ang.sin(), ang.cos()]
    return torch.cat(out, dim=1)


class ViewFusion(nn.Module):
    """Alternating frame / global self-attention over patch tokens of all views."""

    def __init__(self, in_channels, dim=256, heads=4, layers=2, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.dim = dim
        self.project = nn.Conv2d(in_channels, dim, 1)
        self.reference_embed = nn.Parameter(torch.zeros(1, 1, 1, dim))  # added to view-0 tokens only
        self.other_embed = nn.Parameter(torch.zeros(1, 1, 1, dim))
        make = lambda: nn.TransformerEncoderLayer(dim, heads, dim * mlp_ratio, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.frame_blocks = nn.ModuleList(make() for _ in range(layers))
        self.global_blocks = nn.ModuleList(make() for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.reference_embed, std=0.02)
        nn.init.trunc_normal_(self.other_embed, std=0.02)

    def forward(self, feats):
        """feats: (B, V, C, h, w) -> (B*V, dim, h, w)."""
        b, v, c, h, w = feats.shape
        x = self.project(feats.reshape(b * v, c, h, w))  # (B*V, D, h, w)
        x = x.flatten(2).transpose(1, 2).reshape(b, v, h * w, self.dim)  # (B, V, N, D)
        x = x + sincos_2d(h, w, self.dim).to(x.dtype).to(x.device)[None, None]
        view_embed = torch.cat([self.reference_embed, self.other_embed.expand(1, max(v - 1, 0), 1, self.dim)], dim=1)[:, :v]
        x = x + view_embed
        for frame, glob in zip(self.frame_blocks, self.global_blocks):
            x = frame(x.reshape(b * v, h * w, self.dim)).reshape(b, v, h * w, self.dim)   # within each view
            x = glob(x.reshape(b, v * h * w, self.dim)).reshape(b, v, h * w, self.dim)    # across all views
        x = self.norm(x)
        return x.reshape(b * v, h * w, self.dim).transpose(1, 2).reshape(b * v, self.dim, h, w)


class MultiViewDepthNet(nn.Module):
    """images (B, V, 3, H, W) in [0,1] -> depths (B, V, H, W). Works for any V >= 1."""

    def __init__(self, backbone, dim=256, heads=4, layers=2):
        super().__init__()
        self.backbone = backbone
        self.fusion = ViewFusion(backbone.out_channels, dim, heads, layers)
        self.decoder = DepthDecoder(dim)
        self.multiview = True

    def forward(self, images):
        if images.dim() == 4:
            images = images[:, None]
        b, v = images.shape[:2]
        feats = self.backbone(images.flatten(0, 1))  # (B*V, C, h, w) - every view through the same backbone
        fused = self.fusion(feats.reshape(b, v, *feats.shape[1:]))
        return self.decoder(fused, images.shape[-2:]).reshape(b, v, *images.shape[-2:])

    def parameter_counts(self):
        def count(m, trainable):
            return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)
        return {"backbone_total": count(self.backbone, False), "backbone_trainable": count(self.backbone, True),
                "fusion_total": count(self.fusion, False), "fusion_trainable": count(self.fusion, True),
                "decoder_total": count(self.decoder, False), "decoder_trainable": count(self.decoder, True),
                "total": count(self, False), "trainable": count(self, True)}


def build_multiview_model(cfg):
    backbone = build_backbone(cfg["backbone"], cfg["init"], cfg["freeze_backbone"])
    return MultiViewDepthNet(backbone, cfg.get("fusion_dim", 256), cfg.get("fusion_heads", 4), cfg.get("fusion_layers", 2))


def load_multiview_checkpoint(path, device="cpu"):
    from .backbone_train import DEFAULTS
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = {**DEFAULTS, **ckpt["config"]}
    model = MultiViewDepthNet(build_backbone(cfg["backbone"], "random", cfg["freeze_backbone"]),
                              cfg.get("fusion_dim", 256), cfg.get("fusion_heads", 4), cfg.get("fusion_layers", 2))
    model.load_state_dict(ckpt["model"], strict=True)
    model.backbone.init = cfg["init"]
    return model.to(device).eval(), cfg, ckpt


def is_multiview_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return bool(ckpt.get("multiview")) or any(k.startswith("fusion.") for k in ckpt["model"])


@torch.inference_mode()
def predict_views(model, images, device, amp=True, fused=True):
    """images (V,3,H,W) -> (V,H,W) numpy. fused=False runs each view through a single-view model."""
    from .backbone_train import autocast
    model.eval()
    with autocast(device, amp):
        if fused:
            out = model(images[None].to(device))[0]
        else:
            out = model(images.to(device))
    return out.float().cpu().numpy().astype(np.float64)


def cross_view_consistency(pred, sample, scale_mode="shared"):
    """Warp each view's predicted depth into every other view with GT cameras and compare predictions.

    pred: (V,H,W) predicted depths. scale_mode 'shared' = one median scale fitted on view 0 for all
    views (tests whether the model keeps a common scale across views); 'per_view' = each view
    median-aligned to its own GT first (tests shape consistency only). Returns means over ordered pairs.
    """
    depths = sample["reference_depth"].numpy().astype(np.float64)
    masks = sample["point_masks"].numpy().astype(bool)
    ks = sample["intrinsics"].numpy().astype(np.float64)
    c2w = sample["c2w"].numpy().astype(np.float64)
    v = depths.shape[0]
    scales = []
    for i in range(v):
        s = float(np.median(depths[i][masks[i]]) / np.median(pred[i][masks[i]]))
        scales.append(s)
    if scale_mode == "shared":
        scales = [scales[0]] * v
    aligned = [np.where(masks[i], pred[i] * scales[i], 0).astype(np.float32) for i in range(v)]
    pairs, med, frac = {}, [], []
    for a in range(v):
        for b in range(v):
            if a == b:
                continue
            r = reprojection_check(aligned[a], masks[a], ks[a], c2w[a], aligned[b], masks[b], ks[b], c2w[b])
            pairs[f"{a}->{b}"] = r
            if r["median_relative_depth_error"] is not None:
                med.append(r["median_relative_depth_error"]); frac.append(r["fraction_within_2pct"])
    return {"scale_mode": scale_mode, "pairs": pairs,
            "median_relative_depth_error": float(np.mean(med)) if med else None,
            "fraction_within_2pct": float(np.mean(frac)) if frac else None}


def gt_consistency(sample):
    """Same check on the reference depths: the ceiling the renderer's own cameras allow."""
    depths = sample["reference_depth"].numpy().astype(np.float32)
    masks = sample["point_masks"].numpy().astype(bool)
    ks = sample["intrinsics"].numpy().astype(np.float64); c2w = sample["c2w"].numpy().astype(np.float64)
    v = depths.shape[0]; med, frac = [], []
    for a in range(v):
        for b in range(v):
            if a != b:
                r = reprojection_check(depths[a], masks[a], ks[a], c2w[a], depths[b], masks[b], ks[b], c2w[b])
                if r["median_relative_depth_error"] is not None:
                    med.append(r["median_relative_depth_error"]); frac.append(r["fraction_within_2pct"])
    return {"median_relative_depth_error": float(np.mean(med)) if med else None, "fraction_within_2pct": float(np.mean(frac)) if frac else None}
