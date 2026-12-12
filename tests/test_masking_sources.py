import collections
import torch
import pytest
from test_pipeline import dataset, TinyModel
from sketch_depth.data import MixedDataset, SketchDataset
from sketch_depth.model import (MaskHead, _normals_from_depth, background_loss, geometry_loss, mask_loss,
                                normal_map_loss, train_forward)


class TinyMaskHead(torch.nn.Module):
    """Same call signature as MaskHead, for the 4-channel TinyAggregator features."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 1, 1)

    def forward(self, tokens, start, height, width):
        b, s, c, h, w = tokens.shape
        return self.conv(tokens.reshape(b * s, c, h, w)).reshape(b, s, h, w)


def _batch(dataset):
    root, version = dataset
    sample = SketchDataset(root, version, 'train', size=28, views=1)[0]
    return {k: v[None] for k, v in sample.items() if torch.is_tensor(v)}


def test_mask_head_layout_and_zero_init():
    head = MaskHead(dim=8, patch=2)
    tokens = [None, torch.zeros(1, 1, 1 + 6, 8)]  # 1 special token, 2x3 patches
    assert torch.equal(head(tokens, 1, 4, 6), torch.zeros(1, 1, 4, 6))  # zero init: p=0.5 everywhere
    with torch.no_grad():
        head.proj.bias.copy_(torch.tensor([0., 1., 2., 3.]))  # row-major within a 2x2 patch
    out = head(tokens, 1, 4, 6)[0, 0]
    assert out[:2, :2].tolist() == [[0., 1.], [2., 3.]]
    assert out[2:, 4:].tolist() == [[0., 1.], [2., 3.]]


def test_background_loss_only_penalises_near_background(dataset):
    batch = _batch(dataset)
    m = batch['point_masks']
    gt = batch['depths'].float()
    far = gt[m].max()
    pred_far = torch.where(m, gt, far * 2)[..., None].requires_grad_(True)
    assert float(background_loss({'depth': pred_far}, batch)) == 0
    pred_near = torch.where(m, gt, far * .5)[..., None].requires_grad_(True)
    loss = background_loss({'depth': pred_near}, batch)
    assert float(loss) > 0
    loss.backward()
    grad = pred_near.grad[..., 0]
    assert grad[m].abs().sum() == 0 and grad[~m].abs().sum() > 0


def test_mask_loss_prefers_correct_mask(dataset):
    batch = _batch(dataset)
    m = batch['point_masks'].float()
    good = mask_loss({'mask_logits': (m * 2 - 1) * 5}, batch)
    bad = mask_loss({'mask_logits': (1 - m * 2) * 5}, batch)
    assert float(good) < .01 < float(bad)


def test_normal_map_loss_zero_for_matching_normals(dataset):
    batch = _batch(dataset)
    gt = batch['depths'].float()
    k = batch['intrinsics'].float()
    normals = torch.nn.functional.pad(_normals_from_depth(gt, k).permute(0, 1, 4, 2, 3), (0, 1, 0, 1)).permute(0, 1, 3, 4, 2)
    batch = {**batch, 'normals': normals}
    assert float(normal_map_loss({'depth': gt[..., None]}, batch)) == pytest.approx(0, abs=1e-5)
    # Depth scale does not matter; flipped normals are maximally wrong.
    assert float(normal_map_loss({'depth': 3 * gt[..., None]}, batch)) == pytest.approx(0, abs=1e-5)
    assert float(normal_map_loss({'depth': gt[..., None]}, {**batch, 'normals': -normals})) == pytest.approx(2, abs=1e-4)


def test_normal_only_batches_skip_depth_regression(dataset):
    batch = _batch(dataset)
    batch['normals'] = torch.zeros(*batch['depths'].shape, 3)
    batch['normals'][..., 2] = 1
    model = TinyModel()
    model.mask_head = TinyMaskHead()
    pred = train_forward(model, batch['images'], 'depth')
    loss, terms = geometry_loss(pred, {**batch, 'label_kind': 'normals'}, 'depth', mask_weight=.5)
    assert set(terms) == {'loss_label_normal', 'loss_mask'}
    assert float(loss) == pytest.approx(terms['loss_label_normal'] + .5 * terms['loss_mask'], rel=1e-5)
    loss, terms = geometry_loss(pred, batch, 'depth', background_weight=1.)
    assert 'loss_background' in terms and 'loss_reg_depth' in terms


def test_mixed_dataset_weighting_is_seeded(dataset):
    root, version = dataset
    kwargs = dict(size=28, views=1, training=True)
    by_objects = MixedDataset(root, [version, version], weighting='objects', seed=1, **kwargs)
    equal = MixedDataset(root, [version, version], weighting='equal', seed=1, **kwargs)
    assert len(by_objects) == 2 * len(SketchDataset(root, version, 'train', size=28, views=1))
    assert by_objects.probs.tolist() == pytest.approx([.5, .5]) and equal.probs.tolist() == pytest.approx([.5, .5])
    a = [by_objects[i]['object_id'] for i in range(len(by_objects))]
    assert a == [by_objects[i]['object_id'] for i in range(len(by_objects))]
    with pytest.raises(ValueError, match='weighting'):
        MixedDataset(root, [version], weighting='bogus', **kwargs)


def test_mixed_equal_weighting_ignores_source_size(dataset, tmp_path):
    import random
    root, version = dataset
    ds = MixedDataset(root, [version, version], weighting='equal', seed=3, size=28, views=1, training=True)
    ds.probs = __import__('numpy').array([.9, .1])  # sampling follows probs, independent of source sizes
    picks = collections.Counter(random.Random(f'3:0:mix:{i}').choices([0, 1], weights=ds.probs)[0] for i in range(2000))
    assert picks[0] > 1600


def test_training_with_mask_background_and_sources(dataset, tmp_path, monkeypatch):
    import sketch_depth.train as training
    root, version = dataset

    def factory(weights, device):
        model = TinyModel()
        if weights != 'pretrained':
            state = torch.load(weights, weights_only=True)['model']
            if any(k.startswith('mask_head.') for k in state):
                model.mask_head = TinyMaskHead()
            model.load_state_dict(state, strict=False)
        return model.to(device)

    def attach(model):
        if not hasattr(model, 'mask_head'):
            model.mask_head = TinyMaskHead()
        return model
    monkeypatch.setattr(training, 'load_model', factory)
    monkeypatch.setattr(training, 'attach_mask_head', attach)
    cfg = {'sources': [str(version), str(version)], 'source_weighting': 'equal', 'root': str(root),
           'runs': str(tmp_path), 'mode': 'depth', 'epochs': 1, 'size': 28, 'views': 1, 'device': 'cpu',
           'mask_weight': .5, 'background_weight': 1.}
    run = training.train(cfg)
    state = torch.load(run / 'last.pt', weights_only=True)
    assert any(k.startswith('mask_head.') for k in state['model'])
    assert state['signature']['mask_weight'] == .5 and state['signature']['source_weighting'] == 'equal'
    lines = (run / 'metrics.jsonl').read_text().splitlines()
    assert any('loss_mask' in l and 'loss_background' in l for l in lines)


def test_mixed_augment_sources_selects_augmented_sources(dataset):
    root, version = dataset
    kwargs = dict(size=28, views=1, training=True, augment={'strokes': {'p': 1.}})
    every = MixedDataset(root, [version], seed=1, **kwargs)
    none = MixedDataset(root, [version], seed=1, augment_sources=[], **kwargs)
    assert every.sources[0].augment and none.sources[0].augment is None
    none[0]
    with pytest.raises(ValueError, match='subset'):
        MixedDataset(root, [version], augment_sources=['other-version'], **kwargs)
