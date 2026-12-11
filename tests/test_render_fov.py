"""Render-set conversion (scripts/render): per-view field of view survives into the training loader."""
import json
import math

import numpy as np
import pytest

from sketch_depth.geometry import camera, transform, unproject

SIZE = 512
RADIUS = .4


def look_at(eye):  # same convention as scripts/render/render_views.py (OpenCV c2w, z-up world)
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, eye
    return c2w


def sphere_view(c2w, fov):
    """Exact camera-z depth and world normals of a sphere at the origin."""
    f = SIZE / 2 / math.tan(fov / 2)
    K = np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]])
    y, x = np.indices((SIZE, SIZE))
    rays = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ np.linalg.inv(K).T
    d = rays @ c2w[:3, :3].T
    d_unit = d / np.linalg.norm(d, axis=1, keepdims=True)
    o = c2w[:3, 3]
    b = d_unit @ o
    disc = b ** 2 - (o @ o - RADIUS ** 2)
    hit = disc > 0
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), 0)
    depth = np.where(hit, t / np.linalg.norm(rays, axis=1), 0).astype(np.float32)
    points = o + t[:, None] * d_unit
    normal = np.where(hit[:, None], points / RADIUS, 0).astype(np.float16)
    return depth.reshape(SIZE, SIZE), normal.reshape(SIZE, SIZE, 3), K


@pytest.fixture
def render_set(tmp_path):
    from scripts.render.to_gobjaverse import convert
    root = tmp_path / 'data'
    fovs = [math.radians(a) for a in (15, 25, 40, 55)]
    views = []
    for k, fov in enumerate(fovs):
        az, el = math.radians(30 + 90 * k), math.radians(20)
        r = 1.75 * math.tan(.691150367 / 2) / math.tan(fov / 2)  # dolly zoom, as in render_views.py
        c2w = look_at(r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
        depth, normal, K = sphere_view(c2w, fov)
        views.append((depth, normal, c2w, K))
    npz = tmp_path / 'ball.npz'
    np.savez(npz, depth=np.stack([v[0] for v in views]), normal=np.stack([v[1] for v in views]),
             c2w=np.stack([v[2] for v in views]), K=np.stack([v[3] for v in views]), fov=np.array(fovs))
    oid, status = convert(npz, 'testfov', root)
    return root, oid, status, fovs


def test_conversion_keeps_each_views_focal_length_and_passes_qc(render_set):
    root, oid, status, fovs = render_set
    assert oid == 'testfov_ball' and status == 'ok'
    index = json.loads((root / 'index' / f'{oid}.json').read_text())
    assert index['source_id'] == 'testfov/ball' and list(index['views']) == ['00000', '00001', '00002', '00003']
    for (view, rec), fov in zip(index['views'].items(), fovs):
        K, c2w = camera(root / rec['camera'], SIZE, SIZE)
        assert K[0, 0] == pytest.approx(SIZE / 2 / math.tan(fov / 2), rel=1e-6)
        from sketch_depth.geometry import read_depth
        depth, mask = read_depth(root / rec['depth'], c2w)
        world = transform(unproject(depth, K)[mask], c2w)
        # Half-float depth: points land on the sphere to ~1e-3 relative.
        assert np.abs(np.linalg.norm(world, axis=1) - RADIUS).max() < 4e-3
    # Same-size framing under the dolly zoom: foreground fraction is nearly constant across FOVs.
    fractions = [rec['foreground_fraction'] for rec in index['views'].values()]
    assert max(fractions) / min(fractions) < 1.25


def test_official_cameras_keep_the_fixed_focal_length(tmp_path):
    meta = {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1], 'origin': [0, 0, -2]}
    p = tmp_path / 'cam.json'
    p.write_text(json.dumps(meta))
    K, _ = camera(p, 512, 512)
    assert K[0, 0] == pytest.approx(711.111, abs=1e-3) and K[0, 2] == 256
    p.write_text(json.dumps({**meta, 'focal_px_512': 400.}))
    K, _ = camera(p, 256, 256)
    assert K[0, 0] == pytest.approx(200.) and K[1, 1] == pytest.approx(200.)


def test_render_version_inherits_parent_splits_and_loads(render_set, tmp_path):
    from scripts.render.make_version import build_rows
    from sketch_depth.data import open_dataset
    from sketch_depth.manifests import save_version
    root, oid, _, fovs = render_set
    parent = [{'object_id': 'ball', 'source_id': '1/2', 'category': 'x', 'split': 'train', 'views': '0;1', 'notes': ''},
              {'object_id': 'gone', 'source_id': '1/3', 'category': 'x', 'split': 'test', 'views': '0;1', 'notes': ''}]
    rows = build_rows('testfov', parent, 'gobjaverse', root)
    assert [(r['object_id'], r['split']) for r in rows] == [('testfov_ball', 'train'), ('testfov_gone', 'excluded')]
    assert rows[1]['notes'] == 'Render missing or failed'
    # Pairing: an object whose twin set lacks it is excluded here too.
    paired = build_rows('testfov', parent[:1], 'gobjaverse', root, match='testfix')
    assert paired[0]['split'] == 'excluded' and paired[0]['notes'] == 'Paired set testfix: Render missing or failed'
    version = save_version(root / 'datasets', 'testfov-v1', rows, purpose='pilot',
                           metadata={'loader': 'testfov', 'layout': 'campos_512_v4'})
    ds = open_dataset(root, version, 'train', size=518, views=1, verify=True)
    sample = ds[0]
    k = sample['intrinsics'][0].numpy()
    # The loader resizes 512 -> 518; the focal length must follow this view's own FOV, not the fixed one.
    assert any(k[0, 0] == pytest.approx(518 / 2 / math.tan(f / 2), rel=1e-3) for f in fovs)
