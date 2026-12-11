"""Conventional pretrained backbones as frozen or trainable spatial feature extractors.

Reuses torchvision VGG-16 / ResNet-50 and the official DINOv2 hub release; nothing is
re-implemented. Classification heads are dropped. Every backbone normalizes its own input
with ImageNet statistics so callers pass images in [0, 1].
"""
import hashlib
from pathlib import Path
import torch
import torch.nn as nn
import torchvision

BACKBONES = ("vgg16", "resnet50", "dinov2_vits14")
INITS = ("pretrained", "random")
DINOV2_HUB = "facebookresearch/dinov2:main"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class Backbone(nn.Module):
    """Wraps a feature extractor: (B,3,H,W) in [0,1] -> (B,C,h,w)."""

    def __init__(self, name, init, net, out_channels, stride, frozen, provenance, token_grid=False):
        super().__init__()
        self.name, self.init, self.out_channels, self.stride, self.frozen = name, init, out_channels, stride, frozen
        self.provenance, self.token_grid = provenance, token_grid
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        if frozen:
            for p in self.net.parameters():
                p.requires_grad_(False)
            self.net.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.net.eval()  # frozen backbones never update BatchNorm/LayerNorm statistics
        return self

    def forward(self, images):
        x = (images - self.mean) / self.std
        if self.token_grid:
            if x.shape[-1] % 14 or x.shape[-2] % 14:
                raise ValueError("DINOv2 inputs must be multiples of the 14-pixel patch size")
            with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
                tokens = self.net.forward_features(x)["x_norm_patchtokens"]
            h, w = x.shape[-2] // 14, x.shape[-1] // 14
            return tokens.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            return self.net(x)


def build_backbone(name, init="pretrained", frozen=False):
    if name not in BACKBONES:
        raise ValueError(f"backbone must be one of {BACKBONES}")
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}")
    pretrained = init == "pretrained"
    if name == "vgg16":
        weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.vgg16(weights=weights)
        net = model.features[:30]  # through conv5_3 + ReLU; drops the final max-pool and classifier
        prov = {"source": "torchvision.models.vgg16", "weights": str(weights) if weights else None,
                "torchvision": torchvision.__version__}
        return Backbone(name, init, net, 512, 16, frozen, prov)
    if name == "resnet50":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = torchvision.models.resnet50(weights=weights)
        net = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        prov = {"source": "torchvision.models.resnet50", "weights": str(weights) if weights else None,
                "torchvision": torchvision.__version__}
        return Backbone(name, init, net, 2048, 32, frozen, prov)
    # DINOv2 ViT-S/14 from the official hub release (patch tokens, 384-d).
    net = torch.hub.load(DINOV2_HUB, "dinov2_vits14", pretrained=pretrained, trust_repo=True)
    prov = {"source": f"torch.hub {DINOV2_HUB} dinov2_vits14", "pretrained": pretrained, "torch": torch.__version__}
    if pretrained:
        ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
        if ckpt.exists():
            prov["checkpoint_sha256"] = _sha256(ckpt)
    return Backbone(name, init, net, 384, 14, frozen, prov, token_grid=True)
