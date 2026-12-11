import json
import numpy as np
import pytest
import torch
from PIL import Image
from test_pipeline import dataset
from sketch_depth.data import SketchDataset
from sketch_depth.manifests import digest, load_version, save_version


def make_version(root, version):
    rows, info = load_version(version)
    records = {}
    for row in rows:
        oid = row['object_id']
        index = json.loads((root / 'index' / f'{oid}.json').read_text())
        for view in row['views'].split(';'):
            path = root / 'generated' / oid / f'{view}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((28, 28), 123, np.uint8)).save(path)
            records[f'{oid}/{view}'] = {'path': str(path.relative_to(root)), 'sha256': digest(path.read_bytes()),
                                       'source_sha256': index['views'][view]['sha256']['rgb']}
    manifest = root / 'generated/manifest.json'
    manifest.write_text(json.dumps({'size': 28, 'recipe': {'name': 'test'}, 'records': records}))
    return save_version(root / 'datasets', 'drawings', rows, seed=info['seed'],
                        metadata={'drawing_cache': {'manifest': 'generated/manifest.json', 'sha256': digest(manifest.read_bytes())}})


def test_generated_input_preserves_labels_and_views(dataset):
    root, original = dataset; generated = make_version(root, original)
    a = SketchDataset(root, original, 'train', size=28, views=1, training=True)
    b = SketchDataset(root, generated, 'train', size=28, views=1, training=True)
    assert a.asset_hash != b.asset_hash
    for epoch in range(3):
        a.epoch = b.epoch = epoch
        x, y = a[0], b[0]
        assert x['view_ids'] == y['view_ids']
        for key in ('depths','world_points','point_masks','intrinsics','extrinsics','reference_depth','reference_points'):
            assert torch.equal(x[key], y[key]), key
        np.testing.assert_array_equal(x['rgb'], y['rgb'])
        assert torch.allclose(y['images'], torch.full_like(y['images'], 123/255))
    (root / 'generated/manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest changed'):
        SketchDataset(root, generated, 'train', size=28)


def test_generated_image_corruption_and_resolution_rejected(dataset):
    root, original = dataset; generated = make_version(root, original)
    with pytest.raises(ValueError, match='resolution mismatch'):
        SketchDataset(root, generated, 'train', size=42)
    rows, _ = load_version(generated)
    oid = next(r['object_id'] for r in rows if r['split'] == 'train')
    (root / 'generated' / oid / '00000.png').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='image changed'):
        SketchDataset(root, generated, 'train', size=28)
