import math
# AI-generated implementation. Model/loss implementation remains in the licensed upstream checkout.
import fnmatch
import functools
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import torch

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
PRESETS = {"depth": ["depth_head.*"], "point": ["point_head.*"], "camera": ["camera_head.*"],
           "joint": ["depth_head.*", "point_head.*"]}
MASK_PATCH = 14


class MaskHead(torch.nn.Module):
    """Object/background logits per pixel from the aggregator's last-layer patch tokens.

    Kept outside the vendored VGGT code: one LayerNorm + Linear to a 14x14 patch of logits.
    """

    def __init__(self, dim=2048, patch=MASK_PATCH):
        super().__init__()
        self.patch = patch
        self.norm = torch.nn.LayerNorm(dim)
        self.proj = torch.nn.Linear(dim, patch * patch)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, tokens, start, height, width):
        last = [t for t in tokens if t is not None][-1] if isinstance(tokens, (list, tuple)) else tokens
        x = last[:, :, start:].float()
        b, s, _, _ = x.shape
        h, w = height // self.patch, width // self.patch
        logits = self.proj(self.norm(x)).view(b, s, h, w, self.patch, self.patch)
        return logits.permute(0, 1, 2, 4, 3, 5).reshape(b, s, h * self.patch, w * self.patch)


def attach_mask_head(model):
    if not hasattr(model, "mask_head"):
        model.mask_head = MaskHead().to(next(model.parameters()).device)
    return model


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
        if state.get("weights_format") == TRAINED_ONLY:
            model = restore_trained(state, lambda spec: load_model(spec, "cpu"))
        else:
            model = VGGT()
            weights_state = state.get("model", state)
            if any(k.startswith("mask_head.") for k in weights_state):
                attach_mask_head(model)
            model.load_state_dict(weights_state, strict=True)
    return model.to(device)


# Head-only checkpoints. The backbone and untrained heads are frozen copies of the
# base weights, so a checkpoint stores only the trained tensors plus a pointer to,
# and SHA-256 of, the base it must be combined with. Loading rebuilds the full model.
TRAINED_ONLY = "trained-only"


def pretrained_file():
    return Path(os.environ.get("VGGT_WEIGHTS", "data/models/VGGT-1B")) / "model.safetensors"


@functools.lru_cache(maxsize=8)
def _sha256(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path):
    path = Path(path).resolve()
    st = path.stat()
    return _sha256(str(path), st.st_size, st.st_mtime_ns)


def base_record(spec):
    """Identify the weights a training run started from ('pretrained' or a checkpoint path)."""
    if spec == "pretrained":
        f = pretrained_file()
        return {"weights": "pretrained", "sha256": file_sha256(f) if f.exists() else None}
    p = Path(spec)
    if not p.is_file():
        raise ValueError(f"Head-only checkpoints need a single-file base; got {spec!r}")
    return {"weights": str(p), "sha256": file_sha256(p)}


def trained_state(model, trainable_names):
    """Trainable parameters plus buffers owned by the same modules (e.g. norm statistics)."""
    names = set(trainable_names)
    owners = {n.rsplit(".", 1)[0] for n in names}
    buffers = {n for n, _ in model.named_buffers() if n.rsplit(".", 1)[0] in owners}
    state = {k: v for k, v in model.state_dict().items() if k in names or k in buffers}
    if not state:
        raise ValueError("No trainable tensors to save")
    return state


def restore_trained(state, load_base):
    """Rebuild the full model: verified base weights, then the saved trained tensors."""
    base = state["base"]
    if base["weights"] == "pretrained":
        f = pretrained_file()
        found = file_sha256(f) if f.exists() else None
    else:
        found = file_sha256(base["weights"])
    if base["sha256"] is not None and found != base["sha256"]:
        raise ValueError(f"Base weights {base['weights']!r} do not match the checkpoint (sha256 {found} != {base['sha256']})")
    model = load_base(base["weights"])
    if any(k.startswith("mask_head.") for k in state["model"]):
        attach_mask_head(model)
    full = model.state_dict()
    unknown = set(state["model"]) - set(full)
    if unknown:
        raise ValueError(f"Checkpoint tensors absent from base model: {sorted(unknown)[:3]}")
    for k, v in state["model"].items():
        if full[k].shape != v.shape:
            raise ValueError(f"Shape mismatch for {k}: {tuple(v.shape)} vs {tuple(full[k].shape)}")
    model.load_state_dict(state["model"], strict=False)
    return model


def select_parameters(model, mode, patterns=None, camera=False):
    """camera=True: the camera head is also supervised (multi-task camera loss), so it may be trained."""
    if mode not in PRESETS:
        raise ValueError(mode)
    patterns = list(patterns or PRESETS[mode])
    if hasattr(model, "mask_head") and not any(p.startswith("mask_head") for p in patterns):
        patterns.append("mask_head.*")
    named = dict(model.named_parameters())
    selected = set()
    for pattern in patterns:
        matched = {n for n in named if fnmatch.fnmatchcase(n, pattern) or n.startswith(pattern + ".") or n == pattern}
        if not matched:
            raise ValueError(f"Trainable selector matched no parameters: {pattern}")
        selected |= matched
    active = {"aggregator", "mask_head"} | ({"depth_head", "point_head"} if mode == "joint" else {f"{mode}_head"})
    if camera:
        active.add("camera_head")
    bad = [n for n in selected if n.split(".")[0] not in active]
    if bad:
        raise ValueError(f"Selected parameters lack supervision in {mode} mode: {bad[:3]}")
    for name, p in named.items():
        p.requires_grad_(name in selected)
    return sorted(selected)


def train_forward(model, images, mode, camera=False):
    # Avoid running unused dense heads. Keep every head in the model/checkpoint.
    # camera=True additionally runs the camera head (multi-task camera loss in depth/point/joint mode).
    train_backbone = any(p.requires_grad for p in model.aggregator.parameters())
    with torch.set_grad_enabled(train_backbone):
        tokens, start = model.aggregator(images)
    # The pinned aggregator retains only the stages consumed by its dense heads;
    # other entries are None placeholders whose indices must be preserved.
    tokens = [t.float() if t is not None else None for t in tokens] if isinstance(tokens, (list, tuple)) else tokens.float()
    out = {}
    if hasattr(model, "mask_head"):
        with torch.autocast(device_type=images.device.type, enabled=False):
            out["mask_logits"] = model.mask_head(tokens, start, images.shape[-2], images.shape[-1])
    if mode == 'camera':
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = model.camera_head(tokens)
        return {'pose_enc_list': poses, 'pose_enc': poses[-1]}
    if camera:
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = model.camera_head(tokens)
        out['pose_enc_list'], out['pose_enc'] = poses, poses[-1]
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


def _lift(depth, k):
    """Camera-frame 3D points (..., H, W, 3) of a depth map through intrinsics k (..., 3, 3)."""
    h, w = depth.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                          torch.arange(w, device=depth.device, dtype=depth.dtype), indexing='ij')
    rx = (x - k[..., 0, 2, None, None]) / k[..., 0, 0, None, None]
    ry = (y - k[..., 1, 2, None, None]) / k[..., 1, 1, None, None]
    return depth[..., None] * torch.stack([rx, ry, torch.ones_like(rx)], -1)


def _normals_from_depth(depth, k, step=1):
    """Camera-frame surface normals of depth lifted through intrinsics; invariant to global depth scale.

    Forward differences to the neighbours `step` pixels right and down; output is (H-step, W-step).
    """
    pts = _lift(depth, k)
    s = step
    dx = pts[..., :-s, s:, :] - pts[..., :-s, :-s, :]
    dy = pts[..., s:, :-s, :] - pts[..., :-s, :-s, :]
    return torch.nn.functional.normalize(torch.linalg.cross(dx, dy, dim=-1), dim=-1, eps=1e-8)


def depth_normal_loss(pred, batch, steps=(1,), max_jump=None):
    """Mean (1 - cosine) between normals of predicted and reference depth, both lifted with reference intrinsics.

    One normal per pixel from its right/down neighbours `step` pixels away, averaged over `steps`
    (multi-scale; the evaluation uses a 5-pixel span). max_jump drops pixels whose reference depth
    changes by more than that fraction to either neighbour (occlusion edges have no surface normal).
    Defaults reproduce the original single-scale loss.
    """
    d = pred['depth'][..., 0]
    k = batch['intrinsics'].to(d.dtype)
    gt = batch['depths'].to(d.dtype)
    m = batch['point_masks']
    total, used = d.sum() * 0, 0
    for s in steps:
        valid = m[..., :-s, :-s] & m[..., :-s, s:] & m[..., s:, :-s]
        if max_jump is not None:
            c = gt[..., :-s, :-s].clamp_min(1e-8)
            valid = valid & ((gt[..., :-s, s:] - c).abs() <= max_jump * c) & ((gt[..., s:, :-s] - c).abs() <= max_jump * c)
        if valid.sum() < 10:
            continue
        cos = (_normals_from_depth(d, k, s) * _normals_from_depth(gt, k, s)).sum(-1)
        total, used = total + (1 - cos)[valid].mean(), used + 1
    return total / max(used, 1)


def _sample_object_pixels(mask, count, generator=None):
    """Flat indices of `count` pixels drawn uniformly (with replacement) from each frame's mask: (F, count)."""
    flat = mask.reshape(-1, mask.shape[-2] * mask.shape[-1])
    weights = flat.float() + 1e-12 * (~flat.any(-1, keepdim=True)).float()
    return torch.multinomial(weights, count, replacement=True, generator=generator)


def virtual_normal_loss(pred, batch, triplets=8192, min_side=.05, max_cos=.867):
    """Virtual-normal loss (Yin et al., ICCV 2019): compare normals of planes through random point triplets.

    Depth is lifted to 3D with the reference intrinsics. Triplets are drawn from the object mask and kept
    only if, in the reference geometry, every side is at least min_side of the visible-surface diagonal
    and no angle is near 0 or 180 degrees (|cos| < max_cos), so each triangle defines a stable plane.
    Long-range triangles constrain global shape (depth spread relative to image extent), which local
    gradient terms miss. Scale-invariant: uniform depth scaling leaves every triangle's normal unchanged.
    """
    d = pred['depth'][..., 0]
    k = batch['intrinsics'].to(d.dtype)
    gt = batch['depths'].to(d.dtype)
    m = batch['point_masks']
    p_pred = _lift(d, k).reshape(-1, d.shape[-2] * d.shape[-1], 3)
    p_gt = _lift(gt, k).reshape(-1, d.shape[-2] * d.shape[-1], 3)
    flat = m.reshape(p_gt.shape[0], -1)
    losses = []
    for f in range(p_gt.shape[0]):
        if flat[f].sum() < 100:
            continue
        idx = _sample_object_pixels(flat[f:f + 1], 3 * triplets)[0].view(3, triplets)
        g = p_gt[f][idx]  # (3, T, 3)
        q = p_pred[f][idx]
        obj = p_gt[f][flat[f]]
        diag = torch.linalg.vector_norm(obj.max(0).values - obj.min(0).values)
        e = [g[1] - g[0], g[2] - g[1], g[0] - g[2]]
        side = torch.stack([torch.linalg.vector_norm(v, dim=-1) for v in e])
        ok = (side >= min_side * diag).all(0)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            cos = (e[a] * -e[b]).sum(-1) / (side[a] * side[b]).clamp_min(1e-12)
            ok = ok & (cos.abs() < max_cos)
        if ok.sum() < 10:
            continue
        n_gt = torch.nn.functional.normalize(torch.linalg.cross(g[1] - g[0], g[2] - g[0], dim=-1)[ok], dim=-1, eps=1e-8)
        n_pr = torch.nn.functional.normalize(torch.linalg.cross(q[1] - q[0], q[2] - q[0], dim=-1)[ok], dim=-1, eps=1e-8)
        losses.append((n_pr - n_gt).abs().sum(-1).mean())
    return torch.stack(losses).mean() if losses else d.sum() * 0


def ranking_loss(pred, batch, pairs=8192, min_gap=.01, margin=.002, temperature=.002):
    """Depth-ordering loss that mirrors the ordering-accuracy metric but only penalises misordered pairs.

    Pairs of object pixels are drawn uniformly; pairs whose reference depths differ by less than min_gap
    of the visible-surface diagonal are dropped (as in the metric). For the rest, with s = sign of the
    reference depth difference and delta = log d_a - log d_b of the prediction, the loss is a smooth hinge
    temperature * softplus((margin - s * delta) / temperature): near zero once a pair is ordered correctly
    by more than `margin` in log depth, linear when it is wrong. Unlike the plain logistic ranking loss,
    correctly ordered pairs are not pushed further apart, so the loss does not inflate depth spread.
    """
    d = pred['depth'][..., 0].clamp_min(1e-6)
    gt = batch['depths'].to(d.dtype)
    m = batch['point_masks']
    k = batch['intrinsics'].to(d.dtype)
    hw = d.shape[-2] * d.shape[-1]
    flat_m = m.reshape(-1, hw)
    flat_d, flat_gt = d.reshape(-1, hw), gt.reshape(-1, hw)
    p_gt = _lift(gt, k).reshape(-1, hw, 3)
    losses = []
    for f in range(flat_m.shape[0]):
        if flat_m[f].sum() < 100:
            continue
        idx = _sample_object_pixels(flat_m[f:f + 1], 2 * pairs)[0].view(2, pairs)
        obj = p_gt[f][flat_m[f]]
        diag = torch.linalg.vector_norm(obj.max(0).values - obj.min(0).values)
        gap = flat_gt[f][idx[0]] - flat_gt[f][idx[1]]
        keep = gap.abs() > min_gap * diag
        if keep.sum() < 10:
            continue
        s = torch.sign(gap[keep])
        delta = torch.log(flat_d[f][idx[0]][keep]) - torch.log(flat_d[f][idx[1]][keep])
        losses.append((temperature * torch.nn.functional.softplus((margin - s * delta) / temperature)).mean())
    return torch.stack(losses).mean() if losses else d.sum() * 0


def _ink_distance(ink, radius):
    """Chebyshev distance (pixels, truncated at radius) from each pixel to the nearest ink pixel. ink: (N, H, W) bool."""
    near, dist = ink.float()[:, None], torch.zeros_like(ink, dtype=torch.float32)[:, None]
    for _ in range(radius):
        dist = dist + (1 - near)
        near = torch.nn.functional.max_pool2d(near, 3, 1, 1)
    return dist[:, 0]


def soft_lines(depth, k, jump=.03, crease_deg=35., sharp=8.):
    """Differentiable line strength in [0, 1] of a depth map: where the sketch generator would draw a line.

    Depth-jump lines (relative depth step to the right/down neighbour above `jump`) and crease lines (normals two
    pixels apart differ by more than crease_deg), each through a sigmoid so the map has gradients. depth: (N, H, W).
    Returns (N, H-3, W-3), aligned with the top-left pixel.
    """
    d = depth.clamp_min(1e-6)
    logd = d.log()
    step = torch.maximum((logd[:, :-1, 1:] - logd[:, :-1, :-1]).abs(), (logd[:, 1:, :-1] - logd[:, :-1, :-1]).abs())
    jumps = torch.sigmoid(sharp * (step / jump - 1))[:, :-2, :-2]
    smooth = torch.nn.functional.avg_pool2d(d[:, None], 3, 1, 1, count_include_pad=False)[:, 0]
    n = _normals_from_depth(smooth, k, 1)  # (N, H-1, W-1, 3)
    cos = torch.minimum((n[:, :-2, :-2] * n[:, :-2, 2:]).sum(-1), (n[:, :-2, :-2] * n[:, 2:, :-2]).sum(-1))
    target = 1 - math.cos(math.radians(crease_deg))
    creases = torch.sigmoid(sharp * ((1 - cos) / target - 1))
    return 1 - (1 - jumps) * (1 - creases)


def line_consistency_loss(pred, batch, radius=12, recall_weight=0., recall_radius=3, ink_threshold=.5):
    """Label-free cycle loss: lines implied by the predicted depth should coincide with the ink of the input sketch.

    Precision term: predicted line strength times the distance to the nearest ink (a line where nothing is drawn
    is penalised, more so the farther it is). Optional recall term: ink with no predicted line within
    recall_radius pixels. Uses only the input image and the intrinsics, never the depth labels.
    """
    d = pred['depth'][..., 0].float()
    k = batch['intrinsics'].to(d.dtype)
    images = batch['images']
    ink = (images.float().mean(-3) < ink_threshold).flatten(0, -3)
    lines = soft_lines(d.flatten(0, -3), k.flatten(0, -3))
    h, w = lines.shape[-2:]
    dist = _ink_distance(ink, radius)[:, :h, :w].to(d.dtype) / radius
    loss = (lines * dist).mean()
    if recall_weight:
        r = 2 * recall_radius + 1
        near = torch.nn.functional.max_pool2d(lines[:, None], r, 1, recall_radius)[:, 0]
        inked = ink[:, :h, :w]
        if inked.any():
            loss = loss + recall_weight * (1 - near)[inked].mean()
    return loss


def background_loss(pred, batch, margin=.05):
    """Background pixels must be predicted farther than the farthest true object depth (+margin).

    Hinge, normalised by that depth so it is scale-free; zero once the background is far enough.
    """
    d = pred['depth'][..., 0]
    m = batch['point_masks']
    gt = batch['depths'].to(d.dtype)
    far = torch.stack([gt[b, s][m[b, s]].max() if m[b, s].any() else gt.new_tensor(1.)
                       for b in range(gt.shape[0]) for s in range(gt.shape[1])]).view(gt.shape[0], gt.shape[1], 1, 1)
    thr = far * (1 + margin)
    bg = ~m
    if bg.sum() == 0:
        return d.sum() * 0
    return (torch.relu(thr - d) / thr)[bg].mean()


def mask_loss(pred, batch):
    """Binary cross-entropy of the mask head against the object mask (class-balanced)."""
    logits = pred['mask_logits']
    target = batch['point_masks'].to(logits.dtype)
    pos = target.mean().clamp(1e-3, 1 - 1e-3)
    weight = torch.where(target > 0, .5 / pos, .5 / (1 - pos))
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weight)


def normal_map_loss(pred, batch):
    """Mean (1 - cosine) between normals of predicted depth and a label normal map (camera frame).

    For sources with normal labels but no depth (CAD2Sketch). Needs intrinsics to lift depth.
    """
    d = pred['depth'][..., 0]
    k = batch['intrinsics'].to(d.dtype)
    target = torch.nn.functional.normalize(batch['normals'].to(d.dtype), dim=-1)[..., :-1, :-1, :]
    m = batch['point_masks']
    valid = m[..., :-1, :-1] & m[..., :-1, 1:] & m[..., 1:, :-1]
    if valid.sum() < 10:
        return d.sum() * 0
    cos = (_normals_from_depth(d, k) * target).sum(-1)
    return (1 - cos)[valid].mean()


def geometry_loss(pred, batch, mode, depth_weight=1., point_weight=1., consistency_weight=0., confidence_loss=True,
                  grad_weight=1., normal_weight=0., background_weight=0., mask_weight=0., label_normal_weight=1.,
                  normal_steps=(1,), normal_max_jump=None, virtual_normal_weight=0., rank_weight=0., camera_weight=0.,
                  line_weight=0., line_recall_weight=0.):
    upstream()
    loss_module = importlib.import_module("loss")
    extra_terms, extra = {}, torch.zeros((), device=batch["images"].device)
    if camera_weight:
        # Multi-task: also supervise VGGT's camera head (pose + field of view) from the reference camera.
        if 'pose_enc_list' not in pred:
            raise ValueError('camera_weight needs the camera head in the forward pass (train_forward camera=True)')
        result = loss_module.compute_camera_loss(pred, batch)
        extra = extra + camera_weight * result['loss_camera']
        extra_terms.update({k: float(v.detach()) for k, v in result.items()})
    if mask_weight:
        if 'mask_logits' not in pred:
            raise ValueError('mask_weight needs a mask head (attach_mask_head)')
        value = mask_loss(pred, batch)
        extra = extra + mask_weight * value
        extra_terms['loss_mask'] = float(value.detach())
    if batch.get('label_kind', 'depth') == 'normals':
        # Normal-only sources: no depth/point regression; geometry comes from the label normal map.
        if mode != 'depth':
            raise ValueError('Normal-only sources need depth mode')
        normal = normal_map_loss(pred, batch)
        terms = {'loss_label_normal': float(normal.detach()), **extra_terms}
        return label_normal_weight * normal + extra, terms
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
        # The regular regression and spatial terms remain identical. Confidence
        # predictions are diagnostics only when their objective is disabled.
        optimized = {k: v for k, v in result.items() if confidence_loss or not k.startswith('loss_conf_')}
        # grad_weight scales only the multiscale spatial-gradient (depth) / normal (point) term.
        total = total + sum(v * (grad_weight if k.startswith('loss_grad_') else 1.) for k, v in optimized.items()) * weight
        terms.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in result.items()})
    if normal_weight:
        if mode not in ('depth', 'joint'):
            raise ValueError('Depth-normal loss requires the depth head')
        normal = depth_normal_loss(pred, batch, steps=tuple(normal_steps), max_jump=normal_max_jump)
        total = total + normal_weight * normal
        terms['loss_depth_normal'] = float(normal.detach())
    if virtual_normal_weight:
        if mode not in ('depth', 'joint'):
            raise ValueError('Virtual-normal loss requires the depth head')
        value = virtual_normal_loss(pred, batch)
        total = total + virtual_normal_weight * value
        terms['loss_virtual_normal'] = float(value.detach())
    if rank_weight:
        if mode not in ('depth', 'joint'):
            raise ValueError('Ranking loss requires the depth head')
        value = ranking_loss(pred, batch)
        total = total + rank_weight * value
        terms['loss_rank'] = float(value.detach())
    if line_weight:
        if mode not in ('depth', 'joint'):
            raise ValueError('Line-consistency loss requires the depth head')
        value = line_consistency_loss(pred, batch, recall_weight=line_recall_weight)
        total = total + line_weight * value
        terms['loss_line'] = float(value.detach())
    if consistency_weight:
        if mode!='joint':raise ValueError('Depth/point consistency requires both heads')
        consistency=depth_point_consistency(pred,batch)
        total=total+consistency_weight*consistency
        terms['loss_depth_point_consistency']=float(consistency.detach())
    if background_weight:
        if mode not in ('depth', 'joint'):
            raise ValueError('Background loss requires the depth head')
        value = background_loss(pred, batch)
        total = total + background_weight * value
        terms['loss_background'] = float(value.detach())
    terms.update(extra_terms)
    return total + extra, terms
