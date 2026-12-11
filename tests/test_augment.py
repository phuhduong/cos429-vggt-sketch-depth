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
