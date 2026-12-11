"""DifferSketching (Xiao et al. 2022) as a human-sketch evaluation set with dense true depth.

The release has, per model, 2-3 perspective reference renders (mv-img, 800 px, Phong-shaded cyan on
white) and, per sketch, the freehand drawing plus sketch-level ("global") and stroke-level ("reg")
registrations onto the reference render. It has no camera parameters, so we recover each reference
camera by fitting the model's silhouette (and shading, to separate front/back views of symmetric
models) to the render, then ray-cast depth with that camera.

Camera model: pinhole, looking at the model's bbox centre from direction (azimuth, elevation) at
distance `dist` (in bbox diagonals), with roll about the viewing axis, focal f and principal point
(cx, cy) in pixels of an S x S image. Rows of R: x right, y down, z forward (OpenCV).
"""
import json
import re
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize

from .cad2sketch import read_obj


def normalise(vertices):
    lo, hi = vertices.min(0), vertices.max(0)
    return (vertices - (lo + hi) / 2) / np.linalg.norm(hi - lo)


def decimate(vertices, faces, res=150):
    """Vertex clustering on a res^3 grid (vertices pre-normalised to unit bbox diagonal).

    Keeps the silhouette to within ~1 cell; used only for camera fitting, never for the depth labels.
    """
    q = np.floor((vertices + 1) * res).astype(np.int64)
    _, inverse = np.unique(q, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    n = inverse.max() + 1
    centroids = np.zeros((n, 3))
    np.add.at(centroids, inverse, vertices)
    centroids /= np.bincount(inverse, minlength=n)[:, None]
    f = inverse[faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = np.unique(np.sort(f[keep], axis=1), axis=0)
    return centroids, f


def rotation(az, el, roll):
    """World->camera rotation for a camera on the unit sphere at (az, el) looking at the origin."""
    a, e, r = np.deg2rad([az, el, roll])
    pos = np.array([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])  # y-up sphere
    fwd = -pos
    up = np.array([0., 1., 0.])
    if abs(fwd @ up) > .999:
        up = np.array([0., 0., 1.])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    c, s = np.cos(r), np.sin(r)
    roll_m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    return roll_m @ R, pos


def params_to_camera(p, size):
    az, el, roll, dist, f, cx, cy = p
    R, pos = rotation(az, el, roll)
    eye = pos * dist
    K = np.array([[f * size, 0, cx * size], [0, f * size, cy * size], [0, 0, 1.]])
    return K, R, eye


def project(v, K, R, eye):
    cam = (v - eye) @ R.T
    z = cam[:, 2]
    uv = cam[:, :2] / np.maximum(z[:, None], 1e-9) * [K[0, 0], K[1, 1]] + K[:2, 2]
    return uv, z


def silhouette(v, f, K, R, eye, size):
    uv, z = project(v, K, R, eye)
    if (z <= 1e-6).any():
        return np.zeros((size, size), bool)
    tri = np.round(uv[f] * 16).astype(np.int32)  # 4 fractional bits
    img = np.zeros((size, size), np.uint8)
    # One call per triangle: a single fillPoly over many polygons uses even-odd filling, so
    # overlapping front/back faces would cancel.
    for t in tri:
        cv2.fillConvexPoly(img, t, 1, lineType=cv2.LINE_8, shift=4)
    return img.astype(bool)


def triangle_ids(v, f, K, R, eye, size):
    """Visible triangle per pixel (-1 = background): painter's algorithm, far to near."""
    uv, z = project(v, K, R, eye)
    order = np.argsort(-z[f].mean(1))
    img = np.zeros((size, size, 3), np.uint8)
    tri = np.round(uv[f] * 16).astype(np.int32)
    for i in order:
        k = int(i) + 1
        cv2.fillConvexPoly(img, tri[i], (k & 255, (k >> 8) & 255, (k >> 16) & 255), lineType=cv2.LINE_8, shift=4)
    ids = img[..., 0].astype(np.int64) + (img[..., 1].astype(np.int64) << 8) + (img[..., 2].astype(np.int64) << 16)
    return ids - 1


def depth_and_normals(v, f, K, R, eye, size):
    """Exact camera-axis depth by intersecting each pixel ray with its visible triangle's plane."""
    ids = triangle_ids(v, f, K, R, eye, size)
    hit = ids >= 0
    cam_v = (v - eye) @ R.T
    tri = cam_v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    y, x = np.indices((size, size))
    rays = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones((size, size))], -1)
    depth = np.zeros((size, size))
    normals = np.zeros((size, size, 3))
    t = ids[hit]
    nn, p0 = n[t], tri[t, 0]
    denom = (rays[hit] * nn).sum(-1)
    d = (p0 * nn).sum(-1) / np.where(np.abs(denom) > 1e-9, denom, 1e-9)
    depth[hit] = d
    normals[hit] = nn * -np.sign((nn * rays[hit]).sum(-1, keepdims=True))  # face the camera
    ok = hit & np.isfinite(depth) & (depth > 0)
    return np.where(ok, depth, 0).astype(np.float32), normals.astype(np.float32), ok


def target_mask(rgb, size):
    fg = (rgb.astype(int) < 245).any(-1)
    return cv2.resize(fg.astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA) > 0


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def fibonacci(n):
    i = np.arange(n) + .5
    el = np.degrees(np.arcsin(1 - 2 * i / n))
    az = (np.degrees(np.pi * (1 + 5 ** .5) * i)) % 360
    return np.stack([az, el], 1)


def coarse_candidates(v, target, size=96, directions=400, rolls=24, dist=2.5, keep=12, rng=None):
    """Score rotations by vertex-splat silhouette IoU after fitting focal/centre to the target bbox."""
    rng = rng or np.random.default_rng(0)
    sub = v if len(v) <= 4000 else v[rng.choice(len(v), 4000, replace=False)]
    ys, xs = np.nonzero(target)
    t_lo, t_hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
    t_size, t_center = t_hi - t_lo, (t_hi + t_lo) / 2
    kernel = np.ones((5, 5), np.uint8)
    scored = []
    for az, el in fibonacci(directions):
        for roll in np.arange(0, 360, 360 / rolls):
            R, pos = rotation(az, el, roll)
            cam = (sub - pos * dist) @ R.T
            xy = cam[:, :2] / cam[:, 2:3]
            lo, hi = xy.min(0), xy.max(0)
            p_size = hi - lo
            f = float((t_size * p_size).sum() / max((p_size ** 2).sum(), 1e-12))
            c = t_center - f * (hi + lo) / 2
            uv = np.round(xy * f + c).astype(int)
            ok = (uv >= 0).all(1) & (uv < size).all(1)
            img = np.zeros((size, size), np.uint8)
            img[uv[ok, 1], uv[ok, 0]] = 1
            img = cv2.dilate(img, kernel).astype(bool)
            scored.append((iou(img, target), [az, el, roll, dist, f / size, c[0] / size, c[1] / size]))
    scored.sort(key=lambda s: -s[0])
    return [p for _, p in scored[:keep]]


def refine(v, f, target, p0, size=160, maxiter=600):
    def loss(p):
        if not 1.2 <= p[3] <= 20 or p[4] <= 0:
            return 1.
        K, R, eye = params_to_camera(p, size)
        return 1 - iou(silhouette(v, f, K, R, eye, size), target)
    steps = np.array([4, 4, 4, .4, .05 * p0[4], .02, .02])
    simplex = np.vstack([p0] + [p0 + np.eye(7)[i] * steps[i] for i in range(7)])
    res = minimize(loss, p0, method='Nelder-Mead', options={'initial_simplex': simplex, 'maxiter': maxiter, 'xatol': 1e-3, 'fatol': 1e-5})
    return res.x, 1 - res.fun


def shading_score(v, f, p, rgb, size=200):
    """Correlation of |n . view| shading with the render's luminance inside the overlap (front/back tie-break)."""
    K, R, eye = params_to_camera(p, size)
    depth, normals, ok = depth_and_normals(v, f, K, R, eye, size)
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (size, size), interpolation=cv2.INTER_AREA).astype(float)
    tgt = target_mask(rgb, size)
    m = ok & tgt
    if m.sum() < 50:
        return -1.
    y, x = np.indices((size, size))
    rays = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones((size, size))], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    lam = np.abs((normals * rays).sum(-1))
    a, b = lam[m], gray[m]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.
    return float(np.corrcoef(a, b)[0, 1])


def fit_camera(v, f, rgb):
    """Return best camera params and diagnostics for a reference render (vertices pre-normalised)."""
    full_v, full_f = v, f
    for res in (150, 110, 80, 60):
        if len(f) <= 15000:
            break
        v, f = decimate(full_v, full_f, res)
    t96, t128, t320, t400 = (target_mask(rgb, s) for s in (96, 128, 320, 400))
    cands = coarse_candidates(v, t96, keep=6)
    refined = []
    for p0 in cands:
        p, score = refine(v, f, t128, np.array(p0), size=128, maxiter=300)
        refined.append((score, p))
    refined.sort(key=lambda s: -s[0])
    # Polish the near-best candidates at higher resolution.
    refined = [(s2, p2) for s2, p2 in (refine(v, f, t320, p, size=320, maxiter=200)[::-1]
                                        for s, p in refined if s >= refined[0][0] - .02)]
    refined.sort(key=lambda s: -s[0])
    best_iou = refined[0][0]
    # Among near-equal silhouettes (symmetric models: front vs back), pick by shading agreement.
    close = [(s, p) for s, p in refined if s >= best_iou - .01]
    scored = [(shading_score(v, f, p, rgb), s, p) for s, p in close]
    shade, s, p = max(scored, key=lambda t: t[0])
    K, R, eye = params_to_camera(p, 400)
    final_iou = iou(silhouette(full_v, full_f, K, R, eye, 400), t400)
    return p, {'iou_320': float(s), 'iou_400': final_iou, 'shading_corr': float(shade),
               'ties': len(close), 'fit_faces': int(len(f)), 'alternative_shading': sorted(float(t[0]) for t in scored)}


NAME = re.compile(r'^(?P<person>[NP]\d+)_(?P<model_idx>\d+)_(?P<view>\d+)_(?P<model>.+)$')
