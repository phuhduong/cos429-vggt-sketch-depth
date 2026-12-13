"""Procedural "design sketch" inputs: feature lines plus construction lines, stylised like pen strokes.

Drawn from a view's true depth, object mask, camera and the object's 3D bounding box (all G-Objaverse
labels we already have). Only the *input image* is synthesised; the depth labels are unchanged.
Line darkness never encodes depth: every line class gets random, depth-independent opacity.

Elements (each switched on at random per drawing):
  feature lines  silhouette, depth discontinuities, creases (normal change > ~35 deg)
  scaffold       the 12 edges of the 3D bounding box, hidden ones included (designers' first step)
  guide lines    long faint lines from box corners toward the world-axis vanishing points
  axes           centre lines of the box (vertical axis, mid-lines of the top face)
  style          wobble, overshoot, 1-3x overdraw, gaps, pressure (opacity) and width variation
No OpenSketch (or other human) strokes are used, so evaluation on human sketches stays clean.
"""
import cv2
import numpy as np

from .geometry import transform, unproject


def object_bbox(points_list):
    """Axis-aligned world bbox of the object's visible points over several views."""
    pts = np.concatenate([p.reshape(-1, 3) for p in points_list])
    lo, hi = np.percentile(pts, .5, axis=0), np.percentile(pts, 99.5, axis=0)
    return lo, hi


def _smooth_noise(shape, rng, scale, amplitude):
    noise = rng.standard_normal((max(2, shape[0] // scale), max(2, shape[1] // scale))).astype(np.float32)
    return cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) * amplitude


def feature_lines(depth, mask, K, crease_deg=35.):
    pts = unproject(np.where(mask, depth, 0), K).astype(np.float32)
    sil = mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)  # 1-px inner rim
    d = np.where(mask, depth, np.nan).astype(np.float32)
    jump = np.zeros_like(mask)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = d[:d.shape[0] - dy, :d.shape[1] - dx], d[dy:, dx:]
        j = np.abs(a - b) / np.minimum(a, b) > .03
        jump[:j.shape[0], :j.shape[1]] |= np.nan_to_num(j, nan=0).astype(bool)
    # creases from smoothed depth normals
    smooth = cv2.GaussianBlur(pts, (5, 5), 1.2)
    gx = np.zeros_like(smooth); gy = np.zeros_like(smooth)
    gx[:, 1:-1] = smooth[:, 2:] - smooth[:, :-2]
    gy[1:-1] = smooth[2:] - smooth[:-2]
    n = np.cross(gx, gy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    crease = np.zeros_like(mask)
    cos_t = np.cos(np.deg2rad(crease_deg))
    for dy, dx in ((0, 2), (2, 0)):
        c = (n[:n.shape[0] - dy, :n.shape[1] - dx] * n[dy:, dx:]).sum(-1) < cos_t
        crease[:c.shape[0], :c.shape[1]] |= c
    interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return sil, jump & mask, crease & interior


def stylise_raster(lines, rng, wobble=1.5, overdraw=2, gap=.12):
    """Pen-like rendering of a binary line map: displaced copies, gaps, pressure. Returns ink in [0, 1]."""
    h, w = lines.shape
    ink = np.zeros((h, w), np.float32)
    base = lines.astype(np.float32)
    yy, xx = np.indices((h, w), dtype=np.float32)
    for _ in range(max(1, overdraw)):
        mx = xx + _smooth_noise((h, w), rng, 48, wobble)
        my = yy + _smooth_noise((h, w), rng, 48, wobble)
        copy = cv2.remap(base, mx, my, cv2.INTER_LINEAR)
        keep = _smooth_noise((h, w), rng, 24, 1.) > -1.6 * (1 - gap)  # random gaps
        pressure = np.clip(.75 + _smooth_noise((h, w), rng, 64, .25), .25, 1)
        ink = np.maximum(ink, copy * keep * pressure * rng.uniform(.55, 1.))
    if rng.random() < .4:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
    return np.clip(ink, 0, 1)


def _project(points, K, w2c):
    cam = transform(points, w2c)
    z = cam[..., 2:3]
    return cam[..., :2] / np.maximum(z, 1e-6) * [K[0, 0], K[1, 1]] + K[:2, 2], cam[..., 2]


def _stroke(canvas, p0, p1, rng, opacity, width, overshoot=(.05, .25), jitter=.8, repeats=(1, 3)):
    """Straight pen stroke with overshoot, slight angle/offset jitter and repeats (antialiased)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    if not np.isfinite(length) or length < 2:
        return
    u = d / length
    for _ in range(rng.integers(repeats[0], repeats[1] + 1)):
        a = p0 - u * length * rng.uniform(*overshoot) + rng.normal(0, jitter, 2)
        b = p1 + u * length * rng.uniform(*overshoot) + rng.normal(0, jitter, 2)
        pa, pb = np.round(a * 16), np.round(b * 16)
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()) or max(np.abs(pa).max(), np.abs(pb).max()) >= 2 ** 31 - 1:
            continue  # endpoint at/behind the camera plane: not representable for cv2 (int32, 4-bit subpixel)
        layer = np.zeros_like(canvas)
        cv2.line(layer, tuple(int(x) for x in pa), tuple(int(x) for x in pb), 1.,
                 thickness=max(1, int(round(width))), lineType=cv2.LINE_AA, shift=4)
        np.maximum(canvas, layer * opacity * rng.uniform(.7, 1.), out=canvas)


def construction_lines(shape, K, c2w, bbox, rng, p_scaffold=.85, p_guides=.6, p_axes=.5):
    h, w = shape
    canvas = np.zeros((h, w), np.float32)
    lo, hi = bbox
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w2c = np.linalg.inv(c2w)
    uv, z = _project(corners, K, w2c)
    if (z <= 0).any():
        return canvas
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]
    if rng.random() < p_scaffold:
        op = rng.uniform(.25, .6)
        for i, j in edges:
            _stroke(canvas, uv[i], uv[j], rng, op, rng.uniform(1, 1.8))
    if rng.random() < p_guides:
        op = rng.uniform(.12, .35)
        for i in rng.choice(8, size=rng.integers(2, 6), replace=False):
            for axis in rng.choice(3, size=rng.integers(1, 3), replace=False):
                far = corners[i].copy()
                far[axis] += (hi[axis] - lo[axis]) * rng.uniform(3, 8) * (1 if rng.random() < .5 else -1)
                fuv, fz = _project(far[None], K, w2c)
                if fz[0] > 0:
                    _stroke(canvas, uv[i], fuv[0], rng, op, 1, overshoot=(0, .05), repeats=(1, 1))
    if rng.random() < p_axes:
        op = rng.uniform(.2, .45)
        c = (lo + hi) / 2
        axis = int(np.argmax(np.abs(c2w[:3, 1])))  # world axis closest to the image vertical
        a, b = c.copy(), c.copy()
        a[axis], b[axis] = lo[axis] - .1 * (hi[axis] - lo[axis]), hi[axis] + .1 * (hi[axis] - lo[axis])
        (pa, pb), zz = _project(np.stack([a, b]), K, w2c)
        if (zz > 0).all():
            _stroke(canvas, pa, pb, rng, op, 1.2)
        for other in [k for k in range(3) if k != axis]:
            a, b = c.copy(), c.copy()
            a[axis] = b[axis] = hi[axis]
            a[other], b[other] = lo[other], hi[other]
            (pa, pb), zz = _project(np.stack([a, b]), K, w2c)
            if (zz > 0).all() and rng.random() < .7:
                _stroke(canvas, pa, pb, rng, op, 1)
    return canvas


def design_sketch(depth, mask, K, c2w, bbox, rng, construction=True):
    """RGB uint8 drawing (white paper, dark ink). construction=False leaves out the scaffold, guide and axis lines."""
    sil, jump, crease = feature_lines(depth, mask, K)
    lines = sil | jump
    if rng.random() < .85:
        lines |= crease
    ink = stylise_raster(lines, rng, wobble=rng.uniform(.5, 2.2), overdraw=int(rng.integers(1, 4)), gap=rng.uniform(0, .25))
    if construction:
        ink = np.maximum(ink, construction_lines(depth.shape, K, c2w, bbox, rng))
    gray = (255 * (1 - np.clip(ink, 0, 1))).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)
