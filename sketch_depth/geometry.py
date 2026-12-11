# AI-generated implementation. Conventions verified against the official G-Objaverse warp example.
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np


def camera(path, height, width):
    meta = json.loads(Path(path).read_text())
    # Official read_camera_matrix_single followed by convert_pose cancels both y/z flips.
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = np.stack([meta[k] for k in ("x", "y", "z")], axis=1)
    c2w[:3, 3] = meta["origin"]
    if not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-4):
        raise ValueError("Non-orthonormal camera basis")
    # campos_512_v4: official fixed focal length at reference resolution 1024. Our own renders in this
    # layout (scripts/render) vary the field of view and record it as focal_px_512 (focal length in
    # pixels at 512 px, principal point at the centre); official files never carry that key.
    f = meta["focal_px_512"] * width / 512 if "focal_px_512" in meta else 1422.222 * width / 1024
    fy = meta["focal_px_512"] * height / 512 if "focal_px_512" in meta else 1422.222 * height / 1024
    k = np.array([[f, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], np.float32)
    return k, c2w


def read_depth(path, c2w):
    nd = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if nd is None or nd.ndim != 3 or nd.shape[-1] != 4:
        raise ValueError(f"Cannot decode four-channel normal/depth EXR: {path}")
    depth = nd[..., 3].astype(np.float32)
    # Official near-plane background rule. This channel is camera-axis Z, not ray length.
    mask = np.isfinite(depth) & (depth > 0) & (depth >= np.linalg.norm(c2w[:3, 3]) - .867)
    return np.where(mask, depth, 0).astype(np.float32), mask


def unproject(depth, k):
    y, x = np.indices(depth.shape)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(k).T
    return (rays * depth[..., None]).astype(np.float32)


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def resize_aligned(rgb, depth, mask, k, size):
    h, w = depth.shape
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth, (size, size), interpolation=cv2.INTER_NEAREST_EXACT)
    mask = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    k = k.copy()
    k[0] *= size / w
    k[1] *= size / h
    k[0, 2] += (size / w - 1) / 2
    k[1, 2] += (size / h - 1) / 2
    return rgb, depth, mask, k


def reprojection_check(depth_a, mask_a, k_a, c2w_a, depth_b, mask_b, k_b, c2w_b):
    p = transform(unproject(depth_a, k_a), np.linalg.inv(c2w_b) @ c2w_a)
    proj = p @ k_b.T
    z = p[..., 2]
    uv = np.rint(proj[..., :2] / np.maximum(z[..., None], 1e-8)).astype(int)
    h, w = depth_b.shape
    inside = mask_a & (z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    coords, predicted = uv[inside], z[inside]
    observed = depth_b[coords[:, 1], coords[:, 0]]
    valid = mask_b[coords[:, 1], coords[:, 0]]
    # Exclude occluded source surfaces, but keep surfaces incorrectly projected in front.
    visible = valid & (predicted <= observed * 1.02)
    err = np.abs(predicted[visible] - observed[visible]) / observed[visible]
    return {"source_foreground": int(mask_a.sum()), "shared_visible": int(visible.sum()),
            "median_relative_depth_error": float(np.median(err)) if len(err) else None,
            "fraction_within_2pct": float((err < .02).mean()) if len(err) else None,
            "passes": bool(len(err) >= 100 and np.median(err) < .02 and (err < .02).mean() > .8)}


def anchors(mask, points):
    coords = np.argwhere(mask)
    if len(coords) < 4:
        raise ValueError("Too few foreground pixels for calibration")
    # Fixed reference-only selection, independent of either model's predictions.
    p = points[mask]
    a = int(np.argmax(np.linalg.norm(p - p.mean(0), axis=-1)))
    b = int(np.argmax(np.linalg.norm(p - p[a], axis=-1)))
    if np.linalg.norm(p[a] - p[b]) < 1e-6:
        raise ValueError("Degenerate reference calibration baseline")
    return coords[[a, b]]


def evaluate_geometry(pred_depth, pred_points, target_depth, target_points, mask, protocol):
    """A-only scores. Invalid predictions fail explicitly rather than shrinking the mask."""
    selected = mask.copy()
    if not mask.any():
        raise ValueError("No valid foreground")
    if not np.isfinite(pred_depth[mask]).all() or (pred_depth[mask] <= 0).any() or not np.isfinite(pred_points[mask]).all():
        raise ValueError("Invalid foreground prediction")
    anchor_pixels = None
    if protocol == "median":
        depth_scale = float(np.median(target_depth[mask]) / np.median(pred_depth[mask]))
        # Point maps have independent scale. Fit their first-camera z median separately.
        if (pred_points[..., 2][mask] <= 0).any():
            raise ValueError("Non-positive first-camera point depth")
        point_scale = float(np.median(target_points[..., 2][mask]) / np.median(pred_points[..., 2][mask]))
    elif protocol == "known_distance":
        anchor_pixels = anchors(mask, target_points)
        a, b = [tuple(x) for x in anchor_pixels]
        baseline = np.linalg.norm(target_points[a] - target_points[b])
        pred_baseline = np.linalg.norm(pred_points[a] - pred_points[b])
        if pred_baseline < 1e-8:
            raise ValueError("Predicted calibration baseline collapsed")
        point_scale = float(baseline / pred_baseline)
        # For this function depth and point outputs must represent the same geometry.
        depth_scale = point_scale
        selected[a] = selected[b] = False
    else:
        raise ValueError(protocol)
    d = pred_depth * depth_scale
    p = pred_points * point_scale
    error = d[selected] - target_depth[selected]
    relative_error=np.abs(error)/target_depth[selected]
    return {"protocol": protocol, "depth_scale": depth_scale, "point_scale": point_scale,
            "absrel": float(np.mean(relative_error)),
            "min_pixel_absrel":float(relative_error.min()),"max_pixel_absrel":float(relative_error.max()),
            "rmse_render_units": float(np.sqrt(np.mean(error ** 2))),
            "point_l2_render_units": float(np.linalg.norm(p[selected] - target_points[selected], axis=-1).mean()),
            "pixels": int(selected.sum()), "anchor_pixels_yx": anchor_pixels.tolist() if anchor_pixels is not None else None,
            "units": "G-Objaverse rendering units; not verified meters"}
