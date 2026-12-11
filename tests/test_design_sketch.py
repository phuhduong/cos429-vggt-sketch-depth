import numpy as np
from sketch_depth.design_sketch import construction_lines, design_sketch, feature_lines
from sketch_depth.geometry import transform, unproject


def scene():
    """A 0.6-wide cube seen from (1.2, -1.6, 0.9), z-up world, rendered by ray casting a box."""
    size, f = 128, 160.
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float32)
    eye = np.array([1.2, -1.6, .9]); fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, :3] = np.stack([right, down, fwd], 1); c2w[:3, 3] = eye
    rays = unproject(np.ones((size, size), np.float32), K) @ c2w[:3, :3].T
    lo, hi = np.full(3, -.3), np.full(3, .3)
    with np.errstate(divide='ignore', invalid='ignore'):
        t0, t1 = (lo - eye) / rays, (hi - eye) / rays
    tn = np.minimum(t0, t1).max(-1); tf = np.maximum(t0, t1).min(-1)
    mask = (tn < tf) & (tn > 0)
    return np.where(mask, tn, 0).astype(np.float32), mask, K, c2w, (lo, hi)


def test_feature_lines_find_silhouette_and_cube_edges():
    depth, mask, K, c2w, _ = scene()
    sil, jump, crease = feature_lines(depth, mask, K)
    assert sil.sum() > 100 and not (sil & ~mask).any()
    assert crease.sum() > 20  # the three visible inner cube edges


def test_drawing_is_deterministic_and_white_paper():
    depth, mask, K, c2w, box = scene()
    a = design_sketch(depth, mask, K, c2w, box, np.random.default_rng(3))
    b = design_sketch(depth, mask, K, c2w, box, np.random.default_rng(3))
    assert a.shape == (*depth.shape, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    assert np.median(a) == 255 and a.min() < 100


def test_scaffold_covers_object_and_ignores_depth():
    depth, mask, K, c2w, box = scene()
    pts = transform(unproject(depth, K)[mask], c2w)
    assert ((pts >= box[0] - 1e-3) & (pts <= box[1] + 1e-3)).all()
    lines = construction_lines(depth.shape, K, c2w, box, np.random.default_rng(0), p_scaffold=1, p_guides=0, p_axes=0)
    assert lines.max() > 0 and lines.max() <= .6 + 1e-6  # scaffold opacity is capped and depth-free
