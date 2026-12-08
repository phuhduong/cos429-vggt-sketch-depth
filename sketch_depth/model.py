# AI-generated implementation. Model/loss implementation remains in the licensed upstream checkout.
import fnmatch
import importlib
import os
from pathlib import Path
import subprocess
import sys
import torch

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
PRESETS = {"depth": ["depth_head.*"], "point": ["point_head.*"], "camera": ["camera_head.*"],
           "joint": ["depth_head.*", "point_head.*"]}


def upstream():
    path = Path(os.environ.get("VGGT_SOURCE", "vendor/vggt")).resolve()
    if not (path / "vggt/models/vggt.py").exists():
        raise RuntimeError("VGGT source missing. Run scripts/setup_vggt.sh (see docs/pipeline.md).")
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != VGGT_COMMIT:
        raise ValueError(f"Expected pinned VGGT commit {VGGT_COMMIT}; found {commit}")
    for p in (path, path / "training"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return path


def device_for(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(weights="pretrained", device="cpu"):
    upstream()
    from vggt.models.vggt import VGGT
    local = Path(os.environ.get("VGGT_WEIGHTS", "data/models/VGGT-1B"))
    if weights == "pretrained":
        if (local / "model.safetensors").exists() and (local / "config.json").exists():
            model = VGGT.from_pretrained(str(local), local_files_only=True)
        else:
            model = VGGT.from_pretrained("facebook/VGGT-1B")
    elif Path(weights).is_dir():
        model = VGGT.from_pretrained(str(weights), local_files_only=True)
    else:
        state = checkpoint(weights)
        model = VGGT()
        model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device)


def select_parameters(model, mode, patterns=None):
    if mode not in PRESETS:
        raise ValueError(mode)
    patterns = patterns or PRESETS[mode]
    named = dict(model.named_parameters())
    selected = set()
    for pattern in patterns:
        matched = {n for n in named if fnmatch.fnmatchcase(n, pattern) or n.startswith(pattern + ".") or n == pattern}
        if not matched:
            raise ValueError(f"Trainable selector matched no parameters: {pattern}")
        selected |= matched
    active = {"aggregator"} | ({"depth_head", "point_head"} if mode == "joint" else {f"{mode}_head"})
    bad = [n for n in selected if n.split(".")[0] not in active]
    if bad:
        raise ValueError(f"Selected parameters lack supervision in {mode} mode: {bad[:3]}")
    for name, p in named.items():
        p.requires_grad_(name in selected)
    return sorted(selected)


def train_forward(model, images, mode):
    # Avoid running unused dense heads. Keep every head in the model/checkpoint.
    train_backbone = any(p.requires_grad for p in model.aggregator.parameters())
    with torch.set_grad_enabled(train_backbone):
        tokens, start = model.aggregator(images)
    # The pinned aggregator retains only the stages consumed by its dense heads;
    # other entries are None placeholders whose indices must be preserved.
    tokens = [t.float() if t is not None else None for t in tokens] if isinstance(tokens, (list, tuple)) else tokens.float()
    out = {}
    if mode == 'camera':
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = model.camera_head(tokens)
        return {'pose_enc_list': poses, 'pose_enc': poses[-1]}
    for name in (["depth", "point"] if mode == "joint" else [mode]):
        head = getattr(model, f"{name}_head")
        with torch.autocast(device_type=images.device.type, enabled=False):
            value, conf = head(tokens, images=images, patch_start_idx=start)
        key = "depth" if name == "depth" else "world_points"
        out[key], out[key + "_conf"] = value, conf
    return out


def depth_point_consistency(pred, batch):
    """Couple independent heads using reference intrinsics during single-view training.

    Both predictions use the training target's common normalized camera frame.
    This is a training-only geometric constraint; inference still receives images only.
    """
    d=pred['depth'][...,0];points=pred['world_points'];k=batch['intrinsics']
    if d.shape[1]!=1:raise ValueError('Consistency experiment requires single-view batches')
    h,w=d.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device=d.device,dtype=d.dtype),torch.arange(w,device=d.device,dtype=d.dtype),indexing='ij')
    rx=(x-k[...,0,2,None,None])/k[...,0,0,None,None]
    ry=(y-k[...,1,2,None,None])/k[...,1,1,None,None]
    rays=torch.stack([rx,ry,torch.ones_like(rx)],-1)
    lifted=d[...,None]*rays
    return torch.linalg.vector_norm(points-lifted,dim=-1)[batch['point_masks']].mean()


def geometry_loss(pred, batch, mode, depth_weight=1., point_weight=1., consistency_weight=0.):
    upstream()
    loss_module = importlib.import_module("loss")
    if mode == 'camera':
        result = loss_module.compute_camera_loss(pred, batch)
        return result['loss_camera'], {k:float(v.detach()) for k,v in result.items()}
    terms = {}
    total = torch.zeros((), device=batch["images"].device)
    for name in (["depth", "point"] if mode == "joint" else [mode]):
        fn = getattr(loss_module, f"compute_{name}_loss")
        # Matches official example: depth gradient / point normal objective, 98% quantile.
        result = fn(pred, batch, gradient_loss_fn="grad" if name == "depth" else "normal", valid_range=.98)
        weight = depth_weight if name == "depth" else point_weight
        total = total + sum(result.values()) * weight
        terms.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in result.items()})
    if consistency_weight:
        if mode!='joint':raise ValueError('Depth/point consistency requires both heads')
        consistency=depth_point_consistency(pred,batch)
        total=total+consistency_weight*consistency
        terms['loss_depth_point_consistency']=float(consistency.detach())
    return total, terms
