"""Inspect render_views.py outputs: QC numbers plus a preview grid, fixed FOV vs FOV-varied, per object.

Usage: python -m scripts.render.preview RENDER_DIR OUT_DIR [--limit 6]
  RENDER_DIR holds fixed/ and fov/ from render_views.py. Writes OUT_DIR/qc.json and one PNG per object
  (rows: fixed, fov; columns per view: shaded render, depth, normals, design sketch) and converts each
  set into a throwaway data root OUT_DIR/data (index + reprojection QC), never the real data/.

Checks per view: depth-derived normals vs rendered normals (median angle, should be a few degrees;
silhouette and crease pixels are excluded), foreground fraction, camera distance, field of view and
depth relief / distance (perspective strength). Per object: cross-view reprojection QC.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from scripts.render.to_gobjaverse import convert
from sketch_depth.design_sketch import design_sketch, object_bbox
from sketch_depth.geometry import transform, unproject


def depth_normals(depth, K):
    p = unproject(depth, K).astype(np.float64)
    dx = p[1:-1, 2:] - p[1:-1, :-2]
    dy = p[2:, 1:-1] - p[:-2, 1:-1]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    out = np.zeros_like(p); out[1:-1, 1:-1] = n
    return out


def view_qc(depth, normal_world, c2w, K):
    mask = depth > 0
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hi, lo = cv2.dilate(depth, np.ones((3, 3))), cv2.erode(depth, np.ones((3, 3)))
    smooth = inner & ((hi - lo) < .01 * depth.max())
    n_cam = normal_world @ c2w[:3, :3]  # world -> camera frame
    n_cam *= -np.sign((n_cam * unproject(np.ones_like(depth), K)).sum(-1, keepdims=True))  # face the camera
    n_dep = depth_normals(depth, K)
    n_dep *= -np.sign((n_dep * unproject(np.ones_like(depth), K)).sum(-1, keepdims=True))
    ang = np.degrees(np.arccos(np.clip((n_cam * n_dep).sum(-1), -1, 1)))[smooth]
    dist = float(np.linalg.norm(c2w[:3, 3]))
    d = depth[mask]
    return {'fov_deg': round(math.degrees(2 * math.atan(depth.shape[1] / 2 / K[0, 0])), 2), 'distance': round(dist, 3),
            'foreground_fraction': round(float(mask.mean()), 4),
            'relief_over_distance': round(float((np.percentile(d, 95) - np.percentile(d, 5)) / np.median(d)), 4),
            'normal_agreement_median_deg': round(float(np.median(ang)), 2) if ang.size else None,
            'normal_agreement_p90_deg': round(float(np.percentile(ang, 90)), 2) if ang.size else None}


def tiles(z, seed):
    depths, normals, c2ws, Ks = z['depth'], z['normal'].astype(np.float32), z['c2w'], z['K']
    bbox = object_bbox([transform(unproject(d, k)[d > 0], c) for d, k, c in zip(depths, Ks, c2ws) if (d > 0).any()])
    row = []
    for k in range(len(depths)):
        depth, n, c2w, K = depths[k], normals[k], c2ws[k], Ks[k]
        mask = depth > 0
        n_cam = n @ c2w[:3, :3]
        rays = unproject(np.ones_like(depth), K); rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        shade = np.where(mask, .2 + .75 * np.abs((n_cam * rays).sum(-1)), 1.)
        dv = np.ones_like(depth)
        if mask.any():
            lo, hi = np.percentile(depth[mask], [1, 99])
            dv[mask] = .15 + .8 * np.clip((depth[mask] - lo) / max(hi - lo, 1e-6), 0, 1)
        nv = np.where(mask[..., None], (n_cam * [1, -1, -1] + 1) / 2, 1.)
        sk = design_sketch(depth, mask, K, c2w, bbox, np.random.default_rng(seed + k)).astype(np.float32) / 255
        row += [np.repeat(shade[..., None], 3, -1), cv2.applyColorMap((255 * (1 - dv)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1] / 255.,
                nv, sk]
    return np.concatenate([cv2.resize(t.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) for t in row], 1)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('renders'); ap.add_argument('out'); ap.add_argument('--limit', type=int, default=6)
    args = ap.parse_args()
    src, out = Path(args.renders), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in (src / 'fixed').glob('*.npz') if (src / 'fov' / p.name).exists())[:args.limit]
    report = {}
    for stem in stems:
        report[stem] = {}
        rows = []
        for sub in ('fixed', 'fov'):
            z = np.load(src / sub / f'{stem}.npz')
            views = [view_qc(z['depth'][k], z['normal'][k].astype(np.float32), z['c2w'][k], z['K'][k]) for k in range(len(z['depth']))]
            _, status = convert(src / sub / f'{stem}.npz', f'preview{sub}', out / 'data')
            report[stem][sub] = {'reprojection_qc': status, 'views': views}
            grid = tiles(z, 20261207)
            fovs = ', '.join(f"{v['fov_deg']:.0f}" for v in views)
            rows.append(label((grid * 255).clip(0, 255).astype(np.uint8), f'{stem[:12]} {sub}: fov {fovs} deg'))
        cv2.imwrite(str(out / f'{stem}.png'), np.concatenate(rows, 0)[..., ::-1])
        print(stem, json.dumps({s: report[stem][s]['reprojection_qc'] for s in ('fixed', 'fov')}), flush=True)
    (out / 'qc.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
