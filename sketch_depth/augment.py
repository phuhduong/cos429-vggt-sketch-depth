"""Training-time augmentations (G series). All are seeded per object/view/epoch by the caller and off by default.

redraw      a fresh design sketch each epoch (sketch_depth.design_sketch) instead of the frozen cached drawing.
strokes     line-quality perturbation of the drawing only: thickness, opacity, dropped strokes, slight blur.
            Labels are untouched; dropped strokes remove input evidence, they never move lines.
style_mix   with probability p, use another frozen drawing of the same view instead (e.g. Informative Drawings).
hatching    shading strokes on the darker side of the object, from the true normals and a random light direction.
homography  a virtual camera rotation about the camera centre plus zoom and principal-point shift. The image moves
            by H = K' R K^-1; the depth is recomputed exactly as the z of the rotated 3D points, and the pose and
            intrinsics are updated, so drawing, depth, mask and camera stay mutually consistent. Arbitrary
            homographies (shear, general perspective warps) are not used: they correspond to no pinhole camera.
"""
import cv2
import numpy as np

from .geometry import unproject

DEFAULTS = {
    'redraw': False,
    'strokes': None,     # e.g. {'p': 0.8}
    'homography': None,  # e.g. {'p': 0.8, 'max_deg': 10, 'roll_deg': 10, 'zoom': [0.85, 1.15], 'shift': 0.05}
    'style_mix': None,   # e.g. {'p': 0.3, 'version': 'data/datasets/shape-adaptation-10k-v1-informative-cuda'}
    'hatching': None,    # e.g. {'p': 0.5}
}


def rotation(yaw, pitch, roll):
    """Camera-frame rotation (OpenCV axes: x right, y down, z forward); angles in radians."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def camera_homography(image, depth, mask, k, c2w, rng, max_deg=10., roll_deg=10., zoom=(.85, 1.15), shift=.05,
                      min_pixels=100):
    """Re-view the same scene from a rotated/zoomed/shifted camera at the same centre.

    image: HxWx3 uint8 drawing (white paper); depth: HxW camera-axis depth (0 = background); mask: HxW bool;
    k: 3x3 intrinsics; c2w: 4x4 camera-to-world. Returns the same five, transformed. If too little of the object
    stays in view, returns the inputs unchanged.
    """
    h, w = depth.shape
    r = rotation(*np.deg2rad([rng.uniform(-max_deg, max_deg), rng.uniform(-max_deg, max_deg),
                              rng.uniform(-roll_deg, roll_deg)]))
    k2 = k.copy()
    s = rng.uniform(*zoom)
    k2[0, 0] *= s
    k2[1, 1] *= s
    k2[0, 2] += rng.uniform(-shift, shift) * w
    k2[1, 2] += rng.uniform(-shift, shift) * h
    hmat = k2 @ r @ np.linalg.inv(k)  # old pixel -> new pixel
    warp = dict(dsize=(w, h), flags=cv2.INTER_NEAREST)
    # Old camera-frame points, carried to the new pixels; the new depth is their z after rotation.
    pts = unproject(np.where(mask, depth, 0).astype(np.float32), k)
    moved = np.stack([cv2.warpPerspective(pts[..., i], hmat, **warp) for i in range(3)], axis=-1)
    new_mask = cv2.warpPerspective(mask.astype(np.uint8), hmat, **warp).astype(bool)
    new_depth = (moved @ r.T)[..., 2].astype(np.float32)
    new_mask &= new_depth > 0
    if new_mask.sum() < min_pixels:
        return image, depth, mask, k, c2w
    new_depth[~new_mask] = 0
    new_image = cv2.warpPerspective(image, hmat, dsize=(w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    rot = np.eye(4)
    rot[:3, :3] = r.T  # new camera frame -> old camera frame
    return new_image, new_depth, new_mask, k2.astype(k.dtype), c2w @ rot


def stroke_perturb(image, rng, p_thick=.5, p_drop=.5, p_blur=.3):
    """Perturb ink only. image: HxWx3 uint8, dark ink on white."""
    ink = 255. - image[..., 0].astype(np.float32)
    if rng.random() < p_thick:  # thicker or thinner lines
        kernel = np.ones((2, 2), np.uint8) if rng.random() < .7 else np.ones((3, 3), np.uint8)
        ink = cv2.dilate(ink, kernel) if rng.random() < .6 else cv2.erode(ink, np.ones((2, 2), np.uint8))
    if rng.random() < p_drop:  # drop a fraction of connected strokes
        n, labels = cv2.connectedComponents((ink > 40).astype(np.uint8), connectivity=8)
        if n > 2:
            drop = rng.random(n) < rng.uniform(.05, .25)
            drop[0] = False
            ink[drop[labels]] = 0
    ink *= rng.uniform(.6, 1.)  # overall pressure / opacity
    if rng.random() < p_blur:
        ink = cv2.GaussianBlur(ink, (0, 0), rng.uniform(.4, 1.))
    gray = np.clip(255. - ink, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def hatching(image, depth, mask, k, rng, spacing=(6, 12), opacity=(.25, .55), dark=(.25, .5)):
    """Shading hatches on the object's darker side, from the true surface normals and a random light direction.

    Professional and designer sketches shade with parallel strokes; our procedural drawings never do. The hatch
    density follows the reference geometry, so it adds a (true) shape cue rather than noise.
    """
    pts = unproject(np.where(mask, depth, 0).astype(np.float32), k)
    dx, dy = np.zeros_like(pts), np.zeros_like(pts)
    dx[:, :-1], dy[:-1] = pts[:, 1:] - pts[:, :-1], pts[1:] - pts[:-1]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    valid = mask.copy()
    valid[:, :-1] &= mask[:, 1:]
    valid[:-1] &= mask[1:]
    valid &= np.abs(dx[..., 2]) + np.abs(dy[..., 2]) < .05 * np.where(mask, depth, 1)  # skip depth jumps
    light = np.array([rng.uniform(-1, 1), rng.uniform(-1, .2), -1.])  # toward the camera, mostly from above
    light /= np.linalg.norm(light)
    shade = np.clip(-(n @ light), 0, 1)  # n points toward the camera for visible surfaces (negative z)
    y, x = np.indices(depth.shape)
    theta = rng.uniform(0, np.pi)
    s = rng.uniform(*spacing)
    u = x * np.cos(theta) + y * np.sin(theta)
    lines = (u % s) < 1.2
    cut = rng.uniform(*dark)
    ink = valid & (shade < cut) & lines
    if rng.random() < .5:  # cross-hatch the darkest part
        u2 = x * np.cos(theta + np.pi / 2) + y * np.sin(theta + np.pi / 2)
        ink |= valid & (shade < cut * .5) & ((u2 % s) < 1.2)
    out = image.astype(np.float32)
    out[ink] *= 1 - rng.uniform(*opacity)
    return out.astype(np.uint8)
