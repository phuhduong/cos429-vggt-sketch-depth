import json
import numpy as np
import pytest
import torch
from PIL import Image
from sketch_depth.cad2sketch import (Cad2SketchDataset, camera, check_view, decode_normals, normals_from_depth,
                                     raycast_depth, read_obj)
from sketch_depth.manifests import digest, save_version


def cube(tmp_path):
    v = [[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    p = tmp_path / 'shape_2.obj'
    p.write_text('\n'.join(f'v {a} {b} {c}' for a, b, c in v) + '\n' + '\n'.join('f ' + ' '.join(map(str, f)) for f in faces))
    return p


def gl_normal_png(path, depth, K):
    """Encode normals of a depth map the way CAD2Sketch does: OpenGL camera frame, (n + 1) / 2."""
    n = np.zeros(depth.shape + (3,))
    n[:-1, :-1] = normals_from_depth(depth, K)
    gl = np.stack([-n[..., 0], n[..., 1], n[..., 2]], -1)  # inverse of decode_normals
    rgb = np.where((depth > 0)[..., None], (gl + 1) / 2, 0)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(path)


def test_camera_looks_at_object_with_45_degree_fov(tmp_path):
    v, f = read_obj(cube(tmp_path))
    assert f.shape == (12, 3)
    K, R, eye = camera(v, 60, 30, 1.4, size=64)
    assert np.allclose(R @ R.T, np.eye(3))
    center_cam = R @ (np.zeros(3) - eye)
    assert center_cam[2] > 0 and np.allclose(center_cam[:2], 0, atol=1e-9)
    assert K[0, 0] == pytest.approx(32 / np.tan(np.deg2rad(22.5)))
    # world +z (the CAD up axis) projects upward in the image: smaller row index
    top = R @ (np.array([0, 0, .5]) - eye)
    assert top[1] < 0
    depth = raycast_depth(v, f, K, R, eye, size=64)
    assert depth[32, 32] > 0 and depth[0, 0] == 0
    assert depth[depth > 0].min() >= np.linalg.norm(eye) - .87 - 1e-6


def test_published_normal_convention_round_trip(tmp_path):
    v, f = read_obj(cube(tmp_path))
    K, R, eye = camera(v, 55, 40, 1.4, size=64)
    depth = raycast_depth(v, f, K, R, eye, size=64)
    gl_normal_png(tmp_path / 'n.png', depth, K)
    normals, valid = decode_normals(tmp_path / 'n.png')
    check = check_view(depth, normals, valid, K)
    assert check['mask_iou'] > .99 and check['median_normal_deg'] < 2
    flipped = normals * np.array([-1, 1, 1])
    assert check_view(depth, flipped, valid, K)['median_normal_deg'] > 10


def c2s_version(tmp_path, normals=None, drawing=(0, 0, 0, 0)):
    """A one-view CAD2Sketch version of a cube (train/validation/test rows); returns root, version, rows."""
    root = tmp_path / 'data'
    v, f = read_obj(cube(tmp_path))
    K, R, eye = camera(v, 55, 40, 1.4, size=64)
    depth = raycast_depth(v, f, K, R, eye, size=64)
    if normals == 'true':
        normals = np.zeros((64, 64, 3))
        normals[:-1, :-1] = normals_from_depth(depth, K)
    geo = root / 'c2s/geometry/1/a.npz'
    geo.parent.mkdir(parents=True)
    np.savez_compressed(geo, depth=depth, normals=(np.zeros((64, 64, 3)) if normals is None else normals).astype(np.float16))
    png = root / 'c2s/1/npr.png'
    png.parent.mkdir(parents=True)
    Image.new('RGBA', (64, 64), drawing).save(png)
    files = {'geometry': 'c2s/geometry/1/a.npz', 'npr': 'c2s/1/npr.png'}
    index = {'views': {'0': {'K': K.tolist(), 'files': files, 'sha256': {k: digest((root / p).read_bytes()) for k, p in files.items()}}}}
    (root / 'c2s/index').mkdir(parents=True)
    rows = []
    for i, split in enumerate(['train'] + ['validation'] + ['test'] * 8):
        (root / 'c2s/index' / f'c2s-{i}.json').write_text(json.dumps(index))
        rows.append({'object_id': f'c2s-{i}', 'source_id': f'cad2sketch/{i}', 'split': split, 'views': '0'})
    version = save_version(root / 'datasets', 'c2s-test', rows, metadata={'loader': 'cad2sketch', 'index': 'c2s/index',
                                                                         'styles': ['npr'], 'label_kind': 'depth'})
    return root, version, rows


def test_dataset_sample_matches_geometry(tmp_path):
    root, version, rows = c2s_version(tmp_path)
    ds = Cad2SketchDataset(root, version, 'train', size=28, training=True)
    s = ds[0]
    assert s['images'].shape == (1, 3, 28, 28) and float(s['images'].min()) == 1.  # transparent -> white paper
    assert s['point_masks'].any() and s['label_kind'] == 'depth' and s['style'] == 'npr'
    m = s['point_masks'][0]
    pts = s['world_points'][0][m]
    assert float(pts.norm(dim=-1).mean()) == pytest.approx(1, rel=1e-4)  # scene normalisation
    assert torch.allclose(s['depths'][0][m], pts[:, 2].to(s['depths'].dtype), rtol=1e-4)
    with pytest.raises(ValueError, match='cad2sketch/<id>'):
        save_version(root / 'datasets', 'bad', [{**rows[0], 'source_id': '1/2'}],
                     metadata={'loader': 'cad2sketch'})


def test_augmented_sample_keeps_labels_consistent(tmp_path):
    root, version, _ = c2s_version(tmp_path, normals='true', drawing=(0, 0, 0, 255))
    aug = {'homography': {'p': 1., 'max_deg': 10, 'roll_deg': 10, 'zoom': [.9, 1.1], 'shift': .05},
           'strokes': {'p': 1.}, 'hatching': {'p': 1.}, 'redraw': True}
    ds = Cad2SketchDataset(root, version, 'train', size=64, training=True, augment=aug)
    assert set(k for k, v in ds.augment.items() if v) == {'homography', 'strokes', 'hatching'}  # redraw: no cache
    plain = Cad2SketchDataset(root, version, 'train', size=64, training=True)[0]
    changed = 0
    for epoch in range(4):
        ds.epoch = epoch
        s = ds[0]
        changed += not torch.equal(s['depths'], plain['depths'])
        # Each cube face is a plane: its warped 3D points must be orthogonal to its (rotated) label normal.
        # (Finite differences on a nearest-warped depth map follow the old pixel grid, so fit planes instead.)
        m = s['point_masks'][0].numpy()
        pts, label = s['reference_points'][0].numpy()[m], s['normals'][0].numpy()[m]
        faces, which = np.unique(np.round(label, 1), axis=0, return_inverse=True)
        for f in range(len(faces)):
            sel = which.ravel() == f
            if sel.sum() < 30:
                continue
            centred = pts[sel] - pts[sel].mean(0)
            plane = np.linalg.svd(centred, full_matrices=False)[2][-1]
            n = label[sel].mean(0) / np.linalg.norm(label[sel].mean(0))
            assert np.degrees(np.arccos(min(1., abs(plane @ n)))) < 2.5
    assert changed  # the homography moved the camera at least once
    with pytest.raises(ValueError, match='training-only'):
        Cad2SketchDataset(root, version, 'validation', size=64, augment=aug)
