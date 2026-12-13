"""Multi-scale depth-normal, virtual-normal and ranking losses; multi-task camera supervision."""
import json

import pytest
import torch

from test_pipeline import TinyModel, dataset  # noqa: F401  (pytest fixture)
from sketch_depth.model import (_normals_from_depth, depth_normal_loss, geometry_loss, ranking_loss,
                                select_parameters, train_forward, virtual_normal_loss)


def scene(h=64, w=64, f=60.):
    """A tilted plane plus a box raised in front of it: depth (1,1,H,W), with the camera intrinsics."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing='ij')
    depth = 2. + .01 * x + .005 * y
    box = (x > 20) & (x < 40) & (y > 20) & (y < 40)
    depth = torch.where(box, depth - .4, depth)
    k = torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=torch.float64)
    mask = torch.ones(h, w, dtype=torch.bool)
    mask[:4], mask[-4:] = False, False
    return {'depths': depth[None, None], 'intrinsics': k[None, None], 'point_masks': mask[None, None],
            'images': torch.zeros(1, 1, 3, h, w)}


def pred_of(depth):
    return {'depth': depth[..., None].clone()}


def old_depth_normal_loss(pred, batch):
    """The original single-scale implementation, kept verbatim to pin the defaults."""
    d = pred['depth'][..., 0]
    k = batch['intrinsics'].to(d.dtype)
    gt = batch['depths'].to(d.dtype)
    m = batch['point_masks']
    valid = m[..., :-1, :-1] & m[..., :-1, 1:] & m[..., 1:, :-1]
    cos = (_normals_from_depth(d, k) * _normals_from_depth(gt, k)).sum(-1)
    return (1 - cos)[valid].mean()


def test_depth_normal_defaults_unchanged_and_multiscale():
    b = scene()
    torch.manual_seed(0)
    noisy = b['depths'] * (1 + .02 * torch.randn_like(b['depths']))
    assert float(depth_normal_loss(pred_of(noisy), b)) == pytest.approx(float(old_depth_normal_loss(pred_of(noisy), b)), rel=1e-12)
    # Exact up to global scale at every step; pixel noise matters less at wider steps.
    for steps in ((1,), (1, 2, 4)):
        assert float(depth_normal_loss(pred_of(b['depths'] * 3), b, steps=steps, max_jump=.05)) < 1e-10
    one = float(depth_normal_loss(pred_of(noisy), b, steps=(1,)))
    wide = float(depth_normal_loss(pred_of(noisy), b, steps=(4,)))
    assert wide < one
    # Occlusion edges have no surface normal; max_jump removes them from the average.
    assert float(depth_normal_loss(pred_of(noisy), b, max_jump=.05)) != pytest.approx(one, rel=1e-9)


def test_virtual_normal_scale_invariant_and_sees_flattening():
    b = scene()
    torch.manual_seed(0)
    assert float(virtual_normal_loss(pred_of(b['depths'] * 2.5), b)) < 1e-8
    # Squash depth spread around the median: locally smooth, globally wrong shape.
    d = b['depths']
    flat = d.median() + .3 * (d - d.median())
    torch.manual_seed(0)
    vn = float(virtual_normal_loss(pred_of(flat), b))
    assert vn > .05
    # It is a function of the prediction that has a gradient.
    p = pred_of(flat).copy()
    p['depth'].requires_grad_()
    torch.manual_seed(0)
    virtual_normal_loss(p, b).backward()
    assert p['depth'].grad.abs().sum() > 0


def test_ranking_loss_only_penalises_misordered_pairs():
    b = scene()
    d = b['depths']
    torch.manual_seed(0)
    right = float(ranking_loss(pred_of(d), b))
    torch.manual_seed(0)
    exaggerated = float(ranking_loss(pred_of(d ** 3), b))  # same order, larger spread
    torch.manual_seed(0)
    reversed_ = float(ranking_loss(pred_of(10 - d), b))
    assert right < 1e-4 and exaggerated <= right + 1e-6  # no reward for inflating spread beyond the margin
    assert reversed_ > 100 * max(right, 1e-6)
    # Scale-invariant: uses log-depth differences.
    torch.manual_seed(0)
    assert float(ranking_loss(pred_of(d * 7), b)) == pytest.approx(right, abs=1e-9)


def test_geometry_loss_reports_new_terms(monkeypatch):
    import sketch_depth.model as model_module

    class Loss:  # stand-in for VGGT's training loss module (depth regression only)
        @staticmethod
        def compute_depth_loss(pred, batch, **kw):
            return {'loss_conf_depth': pred['depth'].sum() * 0, 'loss_reg_depth': pred['depth'].sum() * 0,
                    'loss_grad_depth': pred['depth'].sum() * 0}

    monkeypatch.setattr(model_module.importlib, 'import_module', lambda name: Loss)
    monkeypatch.setattr(model_module, 'upstream', lambda: None)
    b = scene()
    flat = b['depths'].median() + .3 * (b['depths'] - b['depths'].median())
    loss, terms = geometry_loss(pred_of(flat), b, 'depth', normal_weight=1., normal_steps=(1, 2, 4), normal_max_jump=.05,
                                virtual_normal_weight=1., rank_weight=1.)
    assert {'loss_depth_normal', 'loss_virtual_normal', 'loss_rank'} <= set(terms)
    assert float(loss) == pytest.approx(terms['loss_depth_normal'] + terms['loss_virtual_normal'] + terms['loss_rank'], rel=1e-6)
    with pytest.raises(ValueError, match='camera head'):
        geometry_loss(pred_of(flat), b, 'depth', camera_weight=1.)


def test_multitask_camera_head_is_trained(dataset, tmp_path, monkeypatch):
    import sketch_depth.train as training

    class TinyCamera(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 9)

        def forward(self, tokens):
            return [self.layer(tokens.mean((-2, -1)))]

    def factory(weights, device):
        model = TinyModel()
        model.camera_head = TinyCamera()
        if weights != 'pretrained':
            model.load_state_dict(torch.load(weights, weights_only=True)['model'], strict=False)
        return model.to(device)

    # Without camera supervision the camera head cannot be selected; with it, it can.
    model = factory('pretrained', 'cpu')
    with pytest.raises(ValueError, match='lack supervision'):
        select_parameters(model, 'depth', ['depth_head.*', 'camera_head.*'])
    names = select_parameters(model, 'depth', ['depth_head.*', 'camera_head.*'], camera=True)
    assert any(n.startswith('camera_head') for n in names)
    out = train_forward(model, torch.rand(1, 1, 3, 28, 28), 'depth', camera=True)
    assert {'pose_enc_list', 'pose_enc', 'depth'} <= set(out)

    root, version = dataset
    monkeypatch.setattr(training, 'load_model', factory)
    cfg = {'dataset': str(version), 'root': str(root), 'runs': str(tmp_path / 'runs'), 'mode': 'depth', 'epochs': 1,
           'size': 28, 'views': 1, 'device': 'cpu', 'max_updates': 3, 'save_best': False,
           'trainable': ['depth_head.*', 'camera_head.*'], 'camera_weight': 1., 'virtual_normal_weight': .5,
           'rank_weight': .5, 'normal_weight': .5, 'normal_steps': [1, 2]}
    run = training.train(cfg)
    rows = [json.loads(s) for s in (run / 'metrics.jsonl').read_text().splitlines()]
    steps = [r for r in rows if 'train/loss' in r]
    assert steps and all({'loss_camera', 'loss_virtual_normal', 'loss_rank', 'loss_depth_normal'} <= set(r) for r in steps)
    state = torch.load(run / 'last.pt', weights_only=True)
    assert all(state['signature'][k] == cfg[k] for k in ('camera_weight', 'virtual_normal_weight', 'rank_weight', 'normal_steps'))
    initial = factory('pretrained', 'cpu').state_dict()
    assert not torch.equal(state['model']['camera_head.layer.weight'], initial['camera_head.layer.weight'])



def test_line_consistency_loss_prefers_lines_on_ink():
    from sketch_depth.model import line_consistency_loss, soft_lines
    h = w = 64
    k = torch.tensor([[60., 0, 32], [0, 60., 32], [0, 0, 1]])[None, None]
    depth = torch.full((1, 1, h, w), 2.)
    depth[..., :, 32:] = 3.  # a vertical depth step at x = 32
    lines = soft_lines(depth[0], k[0])
    assert lines[0, 10:50, 31].min() > .9 and lines[0, 10:50, 10].max() < .1
    on, off, none = torch.ones(1, 1, 3, h, w), torch.ones(1, 1, 3, h, w), torch.ones(1, 1, 3, h, w)
    on[..., :, 31:33] = 0   # ink on the step
    off[..., :, 8:10] = 0   # ink far from it
    def loss(images, d, **kw):
        return line_consistency_loss({'depth': d[..., None]}, {'images': images, 'intrinsics': k}, **kw)
    assert loss(on, depth) < .2 * loss(off, depth) < loss(none, depth)
    flat = torch.full((1, 1, h, w), 2.)
    assert loss(on, flat) < 1e-3                                # no lines, nothing to penalise ...
    assert loss(on, flat, recall_weight=1.) > .9                # ... unless ink must be explained
    assert loss(on, depth, recall_weight=1.) < .1
    assert torch.allclose(loss(off, depth), loss(off, depth * 7), atol=1e-5)  # depth-scale invariant
    d = depth.clone().requires_grad_(True)
    loss(off, d).backward()
    assert d.grad.abs().sum() > 0
