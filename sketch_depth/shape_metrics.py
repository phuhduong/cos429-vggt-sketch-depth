"""Visible-surface diagnostics; reference-only masks/pairs, no fitted shift/rotation.

These are diagnostic metrics, not a claim of complete 3D reconstruction quality.
Depth normals use reference intrinsics to isolate surface shape from camera errors.
"""
import hashlib
import cv2
import numpy as np
from .geometry import unproject


def surface_normals(points, step=2):
    normals = np.zeros_like(points, dtype=np.float64)
    dx = points[step:-step, 2*step:] - points[step:-step, :-2*step]
    dy = points[2*step:, step:-step] - points[:-2*step, step:-step]
    n = np.cross(dx, dy)
    length = np.linalg.norm(n, axis=-1)
    normals[step:-step, step:-step] = n / np.maximum(length[..., None], 1e-12)
    valid = np.zeros(points.shape[:2], bool)
    valid[step:-step, step:-step] = np.isfinite(n).all(-1) & (length > 1e-12)
    return normals, valid


def prepare_reference(depth, mask, intrinsics, object_id, pairs=20000):
    depth = np.asarray(depth, dtype=np.float64)
    mask = np.asarray(mask, bool)
    if mask.sum() < 25 or not np.isfinite(depth[mask]).all() or (depth[mask] <= 0).any():
        raise ValueError('Invalid reference surface')
    points = unproject(depth, intrinsics)
    diagonal = float(np.linalg.norm(np.ptp(points[mask], axis=0)))
    relief = float(np.diff(np.percentile(depth[mask], [5, 95]))[0])
    if diagonal < 1e-8:
        raise ValueError('Degenerate visible-surface bounding box')
    # Use a 5x5 stencil, excluding silhouettes and GT depth discontinuities.
    kernel = np.ones((5, 5), np.uint8)
    interior = cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    high = cv2.dilate(depth.astype(np.float32), kernel)
    low = cv2.erode(depth.astype(np.float32), kernel)
    normals, valid = surface_normals(points)
    normal_mask = interior & valid & ((high-low) <= .05*diagonal)
    coords = np.flatnonzero(mask)
    seed = int.from_bytes(hashlib.sha256(object_id.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    # Sampling with replacement is deterministic and independent of predictions.
    a = rng.choice(coords, pairs)
    b = rng.choice(coords, pairs)
    delta = depth.ravel()[a]-depth.ravel()[b]
    keep = np.abs(delta) > .01*diagonal
    return dict(depth=depth, mask=mask, k=intrinsics, points=points, diagonal=diagonal,
                relief=relief, normals=normals, normal_mask=normal_mask,
                pair_a=a[keep], pair_b=b[keep], pair_sign=np.sign(delta[keep]))


def measure_shape(pred_depth, ref, pred_points=None):
    mask, gt = ref['mask'], ref['depth']
    pred_depth = np.asarray(pred_depth, dtype=np.float64)
    if not np.isfinite(pred_depth[mask]).all() or (pred_depth[mask] <= 0).any():
        raise ValueError('Invalid foreground prediction')
    scale = float(np.median(gt[mask])/np.median(pred_depth[mask]))
    aligned = pred_depth*scale
    points = unproject(aligned, ref['k']) if pred_points is None else np.asarray(pred_points)*scale
    error = aligned[mask]-gt[mask]
    centered = (aligned[mask]-np.median(aligned[mask]))-(gt[mask]-np.median(gt[mask]))
    n, valid = surface_normals(points)
    normal_mask = ref['normal_mask']
    # Degenerate predictions count as 180 degrees, not an exclusion.
    angle = np.full(gt.shape, 180., dtype=np.float64)
    ok = valid & normal_mask
    angle[ok] = np.degrees(np.arccos(np.clip(np.sum(n[ok]*ref['normals'][ok], axis=-1), -1, 1)))
    diff = aligned.ravel()[ref['pair_a']]-aligned.ravel()[ref['pair_b']]
    # Ties are wrong; epsilon relative to visible object size.
    correct = (np.sign(diff)==ref['pair_sign']) & (np.abs(diff)>1e-6*ref['diagonal'])
    ratio = np.ptp(np.percentile(aligned[mask], [5,95])) / ref['relief'] if ref['relief']>1e-8 else None
    return {
        'scale':scale, 'absrel':float(np.mean(np.abs(error)/gt[mask])),
        'mae_over_visible_diagonal':float(np.mean(np.abs(error))/ref['diagonal']),
        'rmse_over_visible_diagonal':float(np.sqrt(np.mean(error**2))/ref['diagonal']),
        'rmse_over_depth_relief':float(np.sqrt(np.mean(centered**2))/ref['relief']) if ref['relief']>1e-8 else None,
        'depth_relief_ratio':float(ratio) if ratio is not None else None,
        'normal_mean_deg':float(angle[normal_mask].mean()) if normal_mask.any() else None,
        'normal_below_30deg':float((angle[normal_mask]<30).mean()) if normal_mask.any() else None,
        'normal_pixels':int(normal_mask.sum()),
        'normal_invalid_pixels':int((normal_mask & ~valid).sum()),
        'ordering_accuracy':float(correct.mean()) if len(correct) else None,
        'ordering_pairs':len(correct), 'visible_diagonal':ref['diagonal'], 'reference_depth_relief':ref['relief'],
        'foreground_pixels':int(mask.sum()),
    }
