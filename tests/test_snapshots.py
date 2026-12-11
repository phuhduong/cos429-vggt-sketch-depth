"""Periodic weights-only snapshots (snapshot_every / snapshot_keep) for off-site checkpoint copies."""
import torch

from test_pipeline import TinyModel, dataset  # noqa: F401  (pytest fixture)


def test_snapshots_every_n_updates_match_training_and_do_not_affect_resume(dataset, tmp_path, monkeypatch):
    import sketch_depth.train as training
    root, version = dataset

    def factory(weights, device):
        model = TinyModel()
        if weights != 'pretrained':
            model.load_state_dict(torch.load(weights, weights_only=True)['model'], strict=False)
        return model.to(device)

    monkeypatch.setattr(training, 'load_model', factory)
    cfg = {'dataset': str(version), 'root': str(root), 'runs': str(tmp_path / 'runs'), 'mode': 'depth', 'epochs': 3,
           'size': 28, 'views': 1, 'device': 'cpu', 'max_updates': 6, 'save_best': False,
           'snapshot_every': 2, 'snapshot_keep': 2}
    run = training.train(cfg)
    snaps = sorted(p.name for p in (run / 'snapshots').glob('*.pt'))
    assert snaps == ['step000004.pt', 'step000006.pt']  # step 2 pruned by snapshot_keep
    snap = torch.load(run / 'snapshots' / 'step000006.pt', weights_only=True)
    last = torch.load(run / 'last.pt', weights_only=True)
    assert snap['snapshot'] and snap['step'] == 6 and 'optimizer' not in snap
    assert snap['model'].keys() == last['model'].keys()
    assert all(torch.equal(snap['model'][k], last['model'][k]) for k in snap['model'])
    # Snapshot settings are bookkeeping only: they stay out of the resume signature.
    assert 'snapshot_every' not in last['signature'] and 'snapshot_keep' not in last['signature']
    # Loadable as an evaluation/init checkpoint.
    restored = factory(str(run / 'snapshots' / 'step000006.pt'), 'cpu')
    assert all(torch.equal(restored.state_dict()[k], v) for k, v in snap['model'].items())


def test_pruning_keeps_each_arms_best_and_respects_guards(tmp_path):
    from scripts.pull_snapshots import prune, rank_key
    base = {'ordering_accuracy': .73, 'absrel': .031, 'normal_mean_deg': 34.}
    def entry(arm, step, order, absrel=.031, normal=34.):
        p = tmp_path / f'{arm}-{step}.pt'
        p.write_bytes(b'x' * 1000)
        return {'arm': arm, 'step': step, 'path': str(p),
                'scores': {'depth': {'ordering_accuracy': order, 'absrel': absrel, 'normal_mean_deg': normal}}}
    board = {'A/1': entry('A', 1, .80), 'A/2': entry('A', 2, .78), 'A/3': entry('A', 3, .90, absrel=.05),
             'B/1': entry('B', 1, .70)}
    # Breaking a guard (AbsRel +0.019) ranks below every snapshot that passes, despite the best ordering.
    assert rank_key(board['A/3'], base) < rank_key(board['B/1'], base)
    prune(tmp_path, board, base, budget_gb=2.5e-6)  # room for two 1 kB files
    kept = sorted(k for k, v in board.items() if 'pruned' not in v)
    assert kept == ['A/1', 'B/1']  # each arm's best survives; the rest are removed lowest-ranked first


def test_snapshot_last_takes_one_per_bucket(tmp_path):
    from scripts.snapshot_last import snapshot
    run = tmp_path / 'run'; run.mkdir()
    def epoch_end(step):
        torch.save({'model': {'w': torch.full((2,), float(step))}, 'step': step, 'epoch': 1, 'optimizer': {'x': 1}}, run / 'last.pt')
    epoch_end(6000); assert snapshot(run, 10000) is None          # first bucket not reached
    epoch_end(12000); first = snapshot(run, 10000)
    assert first.name == 'step012000.pt' and 'optimizer' not in torch.load(first, weights_only=True)
    first.unlink()                                                  # pulled and removed remotely
    epoch_end(18000); assert snapshot(run, 10000) is None          # same bucket: not recreated
    epoch_end(24000); assert snapshot(run, 10000).name == 'step024000.pt'
