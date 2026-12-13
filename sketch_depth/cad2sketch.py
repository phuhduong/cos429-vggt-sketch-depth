"""CAD2Sketch (Hähnlein et al. 2022) as a training/evaluation source.

The release ships, per object, the CAD meshes (shape_<n>.obj, the last one is the final shape) and,
per view folder "<theta>_<phi>_<radius>", 256x256 synthetic sketches and a normal map. Its camera
(from the authors' code, render_training_data.py / utils.get_cam_pos_obj_center):
  center = bbox centre of the final mesh, diag = bbox diagonal,
  eye = center + spherical(radius * diag, theta, phi)   (theta from +z, phi in the xy plane, degrees),
  gluLookAt(eye, center, up=+z), gluPerspective(fovy=45 deg, aspect 1), image saved top-down.
  Normal map: (n + 1) / 2 with n in the OpenGL camera frame (x right, y up, z toward the camera).
We ray-cast the final mesh with that camera to get camera-axis depth and a mask, and check the result
against the published normal map before accepting a view.

Drawing styles in the release (training_data/npr_*.png):
  npr                  full method, strokes copied from OpenSketch first-view sketches (contaminates OpenSketch)
  npr_..._professional3  same, stroke library of OpenSketch designer Professional3 (contaminates OpenSketch)
  npr_baseline0        feature lines only, stylised with OpenSketch strokes
  npr_baseline1        construction lines without selection, stylised with OpenSketch strokes
  npr_baseline1_clean  construction lines without selection, plain lines (no OpenSketch strokes)
"""
import json
import random
import re
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .geometry import resize_aligned, unproject
from .manifests import digest, load_version

FOVY = 45.
SIZE = 256
STYLES = {
    'npr': 'npr_{v}.png',
    'professional3': 'npr_{v}_professional3.png',
    'baseline0': 'npr_baseline0_{v}.png',
    'baseline1': 'npr_baseline1_{v}.png',
    'baseline1_clean': 'npr_baseline1_clean_{v}.png',
}
VIEW = re.compile(r'^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)$')


def read_obj(path):
    v, f = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith('v '):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(x.split('/')[0]) for x in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(v) + i for i in idx]
            f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def last_mesh(folder):
    shapes = [(int(m.group(1)), p) for p in Path(folder).glob('shape_*.obj') if (m := re.fullmatch(r'shape_(\d+)\.obj', p.name))]
    if not shapes:
        raise ValueError('No shape_<n>.obj')
    return max(shapes)[1]


def camera(vertices, theta, phi, radius, size=SIZE):
    """Return K (OpenCV, zero-based pixel centres), world->camera R (rows x right, y down, z forward), eye."""
    lo, hi = vertices.min(0), vertices.max(0)
    center, diag = (lo + hi) / 2, np.linalg.norm(hi - lo)
    t, p = np.deg2rad(theta), np.deg2rad(phi)
    r = radius * diag
    eye = center + r * np.array([np.cos(p) * np.sin(t), np.sin(p) * np.sin(t), np.cos(t)])
    d = (center - eye) / np.linalg.norm(center - eye)
    right = np.cross(d, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    R = np.stack([right, -up, d])
    f = (size / 2) / np.tan(np.deg2rad(FOVY) / 2)
    K = np.array([[f, 0, size / 2 - .5], [0, f, size / 2 - .5], [0, 0, 1.]])
    return K, R, eye


def raycast_depth(vertices, faces, K, R, eye, size=SIZE, chunk=8192):
    """Camera-axis depth of the nearest hit per pixel (0 = miss). Möller–Trumbore, numpy."""
    y, x = np.indices((size, size))
    dirs_cam = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x, float)], -1).reshape(-1, 3)
    dirs = dirs_cam @ R  # camera -> world (R orthonormal); z_cam component of each dir is 1, so t == depth
    tri = vertices[faces]
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    s = eye - v0
    depth = np.full(len(dirs), np.inf)
    for i in range(0, len(dirs), chunk):
        dvec = dirs[i:i + chunk, None, :]
        pvec = np.cross(dvec, e2[None])
        det = (e1[None] * pvec).sum(-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        u = (s[None] * pvec).sum(-1) * inv
        qvec = np.cross(s, e1)[None]
        v = (dvec * qvec).sum(-1) * inv
        t = (e2[None] * qvec).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        depth[i:i + chunk] = np.where(hit, t, np.inf).min(1)
    depth = depth.reshape(size, size)
    return np.where(np.isfinite(depth), depth, 0.).astype(np.float32)


def decode_normals(path):
    """Published normal map -> unit normals in our depth-derived convention (see _normals_from_depth):
    OpenCV camera frame (x right, y down, z forward), pointing away from the camera on visible surfaces."""
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(np.float32) / 255
    gl = rgb * 2 - 1
    valid = rgb.max(-1) > 0
    n = np.stack([-gl[..., 0], gl[..., 1], gl[..., 2]], -1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return np.where(valid[..., None], n, 0).astype(np.float32), valid


def normals_from_depth(depth, K):
    pts = unproject(depth, K).astype(np.float64)
    dx = pts[:-1, 1:] - pts[:-1, :-1]
    dy = pts[1:, :-1] - pts[:-1, :-1]
    n = np.cross(dx, dy)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def check_view(depth, normals, normal_valid, K):
    """Agreement between our rendering and the published normal map."""
    mask = depth > 0
    inter, union = (mask & normal_valid).sum(), (mask | normal_valid).sum()
    m = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & normal_valid[:-1, :-1]
    # interior pixels only: published normals are smooth-shaded across creases
    m &= cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))[:-1, :-1].astype(bool)
    cos = (normals_from_depth(depth, K) * normals[:-1, :-1]).sum(-1)
    angle = np.degrees(np.arccos(np.clip(cos[m], -1, 1))) if m.any() else np.array([180.])
    return {'mask_iou': float(inter / max(union, 1)), 'median_normal_deg': float(np.median(angle)),
            'pixels': int(mask.sum())}


class Cad2SketchDataset(Dataset):
    """Single-view samples: a CAD2Sketch drawing, ray-cast depth/mask, published normals, exact intrinsics."""
    single_view_only = True

    # Augmentations that apply to CAD2Sketch's own drawings. redraw and style_mix swap in drawings from a
    # design-sketch cache, which CAD2Sketch does not have (it has its own styles), so they are left off here.
    AUGMENTS = ('strokes', 'hatching', 'homography', 'ink', 'novice')

    def __init__(self, root, version, split, size=518, views=1, training=False, verify=True, augment=None):
        # Always serves one view; callers that need multi-view batches check single_view_only.
        if augment and not training:
            raise ValueError('augment is training-only')
        from .augment import DEFAULTS
        if set(augment or {}) - set(DEFAULTS):
            raise ValueError(f'Unknown augmentations {sorted(set(augment) - set(DEFAULTS))}')
        merged = {**DEFAULTS, **(augment or {})}
        self.augment = {k: merged[k] for k in self.AUGMENTS} if augment and any(merged[k] for k in self.AUGMENTS) else None
        self.root, self.version = Path(root), Path(version)
        rows, self.info = load_version(version)
        meta = self.info['metadata']
        self.styles = meta['styles']
        self.rows = [r for r in rows if r['split'] == split]
        self.size, self.training, self.epoch = size, training, 0
        self.indices = {}
        for row in self.rows:
            idx = json.loads((self.root / meta['index'] / f"{row['object_id']}.json").read_text())
            self.indices[row['object_id']] = idx
            if verify:
                for v in row['views'].split(';'):
                    rec = idx['views'][v]
                    for key, sha in rec['sha256'].items():
                        if digest((self.root / rec['files'][key]).read_bytes()) != sha:
                            raise ValueError(f'Changed CAD2Sketch asset {rec["files"][key]}')
        self.asset_hash = digest(json.dumps(self.indices, sort_keys=True).encode())

    def __len__(self):
        return len(self.rows)

    def _augment(self, object_id, view, drawing, depth, mask, K, normals):
        """Same order and seeding as SketchDataset: hatching -> strokes -> homography."""
        from .augment import camera_homography, hatching, stroke_perturb
        aug = self.augment
        rng = np.random.default_rng(int(digest(f"{self.info['seed']}:{self.epoch}:{object_id}:aug:{view}".encode())[:16], 16))
        if aug['hatching'] and rng.random() < aug['hatching'].get('p', 1.):
            drawing = hatching(drawing, depth, mask, K, rng)
        if aug['strokes'] and rng.random() < aug['strokes'].get('p', 1.):
            drawing = stroke_perturb(drawing, rng)
        if aug['ink'] and rng.random() < aug['ink'].get('p', 1.):
            from .augment import ink_tone
            drawing = ink_tone(drawing, rng)
        if aug['novice'] and rng.random() < aug['novice'].get('p', 1.):
            from .augment import novice_marks
            drawing = novice_marks(drawing, mask, rng)
        if aug['homography'] and rng.random() < aug['homography'].get('p', 1.):
            hp = {k: v for k, v in aug['homography'].items() if k != 'p'}
            drawing, depth2, mask2, K2, c2w = camera_homography(drawing, depth, mask, K, np.eye(4), rng, **hp)
            if K2 is not K:  # applied (not the too-little-in-view fallback): carry the normal labels along
                r = c2w[:3, :3].T  # old camera frame -> new camera frame
                hmat = K2 @ r @ np.linalg.inv(K)
                h, w = depth.shape
                normals = cv2.warpPerspective(normals, hmat, dsize=(w, h), flags=cv2.INTER_NEAREST) @ r.T.astype(np.float32)
                normals[~mask2] = 0
            depth, mask, K = depth2, mask2, K2
        return drawing, depth, mask, K, normals

    def __getitem__(self, i):
        row = self.rows[i]
        ids = row['views'].split(';')
        rng = random.Random(f"{self.info['seed']}:{self.epoch}:{row['object_id']}")
        view = rng.choice(ids) if self.training else ids[0]
        rec = self.indices[row['object_id']]['views'][view]
        styles = [s for s in self.styles if s in rec['files']]
        style = rng.choice(styles) if self.training else styles[0]
        with Image.open(self.root / rec['files'][style]) as im:
            rgba = im.convert('RGBA')
            rgb = np.array(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB'))
        with np.load(self.root / rec['files']['geometry']) as z:
            depth, normals = z['depth'], z['normals'].astype(np.float32)
        mask = depth > 0
        K = np.asarray(rec['K'], np.float64)
        drawing = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        _, depth, mask, K = resize_aligned(rgb, depth, mask, K, self.size)
        normals = cv2.resize(normals, (self.size, self.size), interpolation=cv2.INTER_NEAREST_EXACT)
        if self.augment:
            drawing, depth, mask, K, normals = self._augment(row['object_id'], view, drawing, depth, mask, K, normals)
        points = unproject(depth, K)
        scale = float(np.linalg.norm(points[mask], axis=-1).mean())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid scene normalization')
        points[~mask] = 0
        eye4 = np.eye(4)
        return {'images': torch.from_numpy(drawing.transpose(2, 0, 1)[None].astype(np.float32) / 255),
                'depths': torch.from_numpy(depth[None] / scale),
                'world_points': torch.from_numpy(points[None] / scale),
                'point_masks': torch.from_numpy(mask[None]),
                'normals': torch.from_numpy(normals[None]),
                'intrinsics': torch.from_numpy(K[None]),
                'extrinsics': torch.from_numpy(eye4[None, :3].astype(np.float32)),
                'reference_depth': torch.from_numpy(depth[None]),
                'reference_points': torch.from_numpy(points[None]),
                'c2w': torch.from_numpy(eye4[None]),
                'normalization_scale': scale, 'label_kind': self.info['metadata'].get('label_kind', 'depth'),
                'object_id': row['object_id'], 'view_ids': [view], 'style': style,
                'rgb': rgb[None], 'recipe': {'name': 'cad2sketch', 'style': style}}
