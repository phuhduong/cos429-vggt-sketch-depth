import cv2
import numpy as np

from sketch_depth.augment import camera_homography, stroke_perturb
from sketch_depth.geometry import transform, unproject


def scene(h=96, w=96):
    """A tilted plane with a bump, seen by a pinhole camera."""
    k = np.array([[90., 0, (w - 1) / 2], [0, 90., (h - 1) / 2], [0, 0, 1]])
    y, x = np.indices((h, w))
    depth = (2. + .004 * x + .3 * np.exp(-((x - 48) ** 2 + (y - 48) ** 2) / 300.)).astype(np.float32)
    mask = (x - 48) ** 2 + (y - 48) ** 2 < 35 ** 2
    depth[~mask] = 0
    c2w = np.eye(4)
    c2w[:3, 3] = [.1, -.2, .3]
    image = np.full((h, w, 3), 255, np.uint8)
    image[mask & ((x + y) % 7 == 0)] = 0
    return image, depth, mask, k, c2w


def test_homography_keeps_world_geometry():
    image, depth, mask, k, c2w = scene()
    rng = np.random.default_rng(0)
    img2, d2, m2, k2, c2w2 = camera_homography(image, depth, mask, k, c2w, rng, max_deg=8, roll_deg=8)
    assert m2.sum() > 500 and (d2[m2] > 0).all() and (d2[~m2] == 0).all()
    # Every new pixel's world point lies on the original surface: project it into the original camera,
    # and its depth there matches the original depth at that pixel.
    world = transform(unproject(d2, k2), c2w2)[m2]
    cam = transform(world, np.linalg.inv(c2w))
    uv = cam @ k.T
    u, v = np.round(uv[:, 0] / uv[:, 2]).astype(int), np.round(uv[:, 1] / uv[:, 2]).astype(int)
    ok = (u >= 0) & (u < 96) & (v >= 0) & (v < 96)
    assert ok.mean() > .99
    rel = np.abs(cam[ok, 2] - depth[v[ok], u[ok]]) / cam[ok, 2]
    assert np.median(rel) < 1e-3 and np.mean(rel < .01) > .97


def test_homography_identity_when_object_leaves_view():
    image, depth, mask, k, c2w = scene()
    out = camera_homography(image, depth, mask, k, c2w, np.random.default_rng(1), max_deg=0, roll_deg=0,
                            zoom=(1, 1), shift=0, min_pixels=10 ** 9)
    assert out[1] is depth and out[3] is k


def test_stroke_perturb_changes_only_ink():
    image, *_ = scene()
    out = stroke_perturb(image, np.random.default_rng(3), p_thick=1, p_drop=1, p_blur=0)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert (out[image[..., 0] == 255][:, 0] >= 200).mean() > .9  # paper stays (nearly) white


def test_novice_marks_break_the_outline_and_add_ink_off_the_object():
    from sketch_depth.augment import novice_marks
    size = 256
    mask = np.zeros((size, size), bool)
    cv2.circle(mask.view(np.uint8), (128, 128), 70, 1, -1)
    image = np.full((size, size, 3), 255, np.uint8)
    cv2.circle(image, (128, 128), 70, (0, 0, 0), 2)
    rim = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    outside = ~cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    covered, off = [], []
    for seed in range(20):
        out = novice_marks(image, mask, np.random.default_rng(seed))
        assert out.shape == image.shape and out.dtype == np.uint8
        ink = out[..., 0] < 128
        covered.append(cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)[rim].mean())
        off.append(ink[outside].sum() / max(ink.sum(), 1))
    assert .65 < np.mean(covered) < .95   # DifferSketching novices: 0.85
    assert .01 < np.mean(off) < .15       # DifferSketching novices: 0.057
    assert (novice_marks(image, mask, np.random.default_rng(3)) == novice_marks(image, mask, np.random.default_rng(3))).all()


def test_ink_tone_darkens_ink_and_keeps_paper_white():
    from sketch_depth.augment import ink_tone
    image = np.full((64, 64, 3), 255, np.uint8)
    image[30:33, 5:60] = 150
    for seed in range(10):
        out = ink_tone(image, np.random.default_rng(seed))
        assert out[30:33, 10:55].mean() <= 150 and out[:20].min() == 255 and out.shape == image.shape


def test_design_sketch_without_construction_lines_stays_on_the_object():
    from sketch_depth.design_sketch import design_sketch
    size = 128
    mask = np.zeros((size, size), bool); mask[40:90, 40:90] = True
    depth = np.where(mask, 2., 0.).astype(np.float32)
    k = np.array([[150., 0, 64], [0, 150., 64], [0, 0, 1]]); c2w = np.eye(4)
    bbox = (np.array([-.3, -.3, 1.8]), np.array([.3, .3, 2.2]))
    far = ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    off = [(design_sketch(depth, mask, k, c2w, bbox, np.random.default_rng(s), construction=False)[..., 0][far] < 200).sum() for s in range(8)]
    assert sum(off) == 0
