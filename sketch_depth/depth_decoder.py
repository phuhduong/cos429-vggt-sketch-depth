"""One small convolutional depth decoder shared by every backbone.

Only the first 1x1 projection depends on the backbone's channel count, so decoder capacity
is matched across models up to that layer. Output is positive depth via exp, like VGGT's
depth head activation, resized to the input resolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthDecoder(nn.Module):
    def __init__(self, in_channels, width=256, channels=(128, 64, 32)):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(in_channels, width, 1), nn.ReLU(inplace=True))
        blocks, prev = [], width
        for c in channels:
            blocks.append(nn.Sequential(nn.Conv2d(prev, c, 3, padding=1), nn.ReLU(inplace=True)))
            prev = c
        self.blocks = nn.ModuleList(blocks)  # each block runs after a x2 bilinear upsample
        self.head = nn.Conv2d(prev, 1, 1)

    def forward(self, features, out_size):
        x = self.project(features)
        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(x)
        x = self.head(x)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return torch.exp(x.clamp(-8, 8))[:, 0]


class DepthNet(nn.Module):
    def __init__(self, backbone, decoder=None):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder or DepthDecoder(backbone.out_channels)

    def forward(self, images):
        return self.decoder(self.backbone(images), images.shape[-2:])

    def parameter_counts(self):
        def count(m, trainable):
            return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)
        return {"backbone_total": count(self.backbone, False), "backbone_trainable": count(self.backbone, True),
                "decoder_total": count(self.decoder, False), "decoder_trainable": count(self.decoder, True),
                "total": count(self, False), "trainable": count(self, True)}


def depth_loss(pred, target, mask, gradient_weight=0.5, scales=4):
    """Masked L1 on normalized depth plus multi-scale L1 of adjacent-pixel differences.

    Mirrors the regression + gradient structure of the official VGGT depth objective used
    in this repository, without its confidence term. All tensors are (B,H,W); mask is bool.
    """
    if mask.sum() < 1:
        raise ValueError("Empty foreground mask")
    l1 = (pred - target).abs()[mask].mean()
    grad = pred.new_zeros(())
    p, t, m = pred[:, None], target[:, None], mask[:, None].float()
    for _ in range(scales):
        valid = m > 0.5
        for axis in (-1, -2):
            dp = torch.diff(p, dim=axis)
            dt = torch.diff(t, dim=axis)
            v = torch.narrow(valid, axis, 0, valid.shape[axis] - 1) & torch.narrow(valid, axis, 1, valid.shape[axis] - 1)
            if v.any():
                grad = grad + (dp - dt).abs()[v].mean()
        if min(p.shape[-2:]) < 4:
            break
        p, t = F.avg_pool2d(p, 2), F.avg_pool2d(t, 2)
        m = -F.max_pool2d(-m, 2)  # a pooled pixel is valid only if all four sources were valid
    return l1 + gradient_weight * grad, {"loss_l1": float(l1.detach()), "loss_grad": float(grad.detach())}
