"""scripts/wandb_sync.py: incremental, duplicate-free mirroring of metrics.jsonl to W&B (offline mode)."""
import json

import pytest


def test_windows_average_blocks_and_pass_epoch_events():
    from scripts.wandb_sync import complete_lines, windows
    lines = [json.dumps({'step': s, 'epoch': 0, 'train/loss': float(s), 'loss_rank': 1.}) + '\n' for s in range(1, 5)]
    lines.append(json.dumps({'epoch': 0, 'step': 4, 'selection_score': .02, 'best': .02}) + '\n')
    lines.append('{"step": 5, "trai')  # partial line still being written
    ev = windows(complete_lines(lines), 2)
    assert ev[0] == {'train/step': 2, 'train/epoch': 0, 'train/loss': 1.5, 'train/loss_rank': 1.}
    assert ev[1]['train/step'] == 4 and ev[1]['train/loss'] == 3.5
    assert ev[2] == {'train/step': 4, 'val/selection_score': .02, 'val/epoch': 1}
    assert len(complete_lines(lines)) == 5


def test_cycle_is_incremental(tmp_path, monkeypatch):
    pytest.importorskip('wandb')
    import scripts.wandb_sync as sync
    monkeypatch.setenv('WANDB_MODE', 'offline'); monkeypatch.setenv('WANDB_DIR', str(tmp_path))
    monkeypatch.setattr(sync, 'STATE', tmp_path / 'state.json')
    monkeypatch.setattr(sync, 'LEADERBOARD', tmp_path / 'missing.json')
    lines = [json.dumps({'step': s, 'epoch': 0, 'train/loss': 1.}) + '\n' for s in range(1, 101)]
    calls = []
    version = {'mtime': 1.}

    def fake_fetch(host, collections, offsets, mtimes):
        calls.append((dict(offsets), dict(mtimes)))
        d = 'runs/sketchdata/A1/r1'
        start = offsets.get(d, 0)
        res = 'runs/sketchdata/pretrained/differsketching/results.json'
        results = {} if mtimes.get(res) == version['mtime'] else {res: {'mtime': version['mtime'], 'values': {'x': 1.}}}
        return {'runs/sketchdata/A1': {'collection': 'sketchdata', 'arm': 'A1', 'results': {}, 'final': None,
                                       'peeks': {'10000': {h: {'ordering_accuracy': .8, 'absrel': .03, 'normal_mean_deg': 31.}
                                                           for h in ('depth', 'point')}},
                                       'runs': {d: {'run_id': 'r1', 'status': 'running', 'start': start, 'lines': lines[start:],
                                                    'info': None if start else {'config': {'lr': 1e-6}, 'trainable_parameters': 1}}}},
                'runs/sketchdata/pretrained': {'collection': 'sketchdata', 'arm': 'pretrained', 'runs': {}, 'peeks': {},
                                               'final': None, 'results': results}}

    monkeypatch.setattr(sync, 'fetch', fake_fetch)
    args = type('A', (), {'hosts': ['aws'], 'project': 'test', 'entity': None, 'window': 50, 'full': True, 'only_sketchdata': False})()
    state = {}
    sync.cycle(args, state)
    assert state['aws']['runs/sketchdata/A1/r1'] == {'offset': 100, 'evals': [10000], 'final': False}
    assert 'runs/sketchdata/pretrained#results' in state['aws']  # summary-only arm
    sync.cycle(args, state)  # nothing new: offsets and result mtimes are passed back, nothing re-sent
    assert calls[-1][0]['runs/sketchdata/A1/r1'] == 100
    assert calls[-1][1] == {'runs/sketchdata/pretrained/differsketching/results.json': 1.}
    version['mtime'] = 2.  # a results file changes: re-sent once
    sync.cycle(args, state)
    assert state['_results']['aws']['runs/sketchdata/pretrained/differsketching/results.json'] == 2.


def test_run_identity_names_and_plan_ids():
    from scripts.wandb_sync import run_identity
    wid, name, group, extra = run_identity('sketchdata', 'E3', 'r9')
    assert (wid, name, group) == ('E3-r9', 'E3 · G-Objaverse design sketches', 'E · data sources')
    assert extra['experiment_id'] == 'E3' and not extra['superseded']
    assert run_identity('sketchdata', 'A2', 'r')[2] == 'A · loss & multi-task ablations'
    assert run_identity('sketchdata', 'pretrained', 'eval')[2] == 'baselines'
    assert run_identity('sketchdata', 'E1', 'old', superseded=True)[1] == 'E1 · CAD2Sketch (superseded attempt)'
    assert run_identity('adroit', 'depth-grad2', 'r1')[:3] == ('adroit-benchmark-depth-grad2-r1', 'depth-grad2', 'earlier · adroit-benchmark')
    assert run_identity('adroit', 'point-n1000-e5', 'r')[3]['plan_id'] == 'bench-B2'
    assert run_identity('geometry-suite', 'e07-point500', 'r')[1:3] == ('e07-point500', 'earlier · geometry-suite')


def test_compact_logging_keeps_only_headline_charts():
    from scripts.wandb_sync import flat_eval, windows
    lines = [json.dumps({'step': s, 'epoch': 0, 'lr': 1e-6, 'loss_reg_depth': .1, 'train/loss': 1., 'train/grad_norm': 2.}) + '\n'
             for s in range(1, 51)] + [json.dumps({'step': 50, 'epoch': 0, 'selection_score': .8, 'best': True}) + '\n']
    keys = set().union(*windows(lines, 50, compact=True))
    assert keys == {'train/step', 'train/loss', 'train/grad_norm', 'val/selection_score'}
    s = {'ordering_accuracy': .8, 'absrel': .03, 'normal_mean_deg': 30.}
    e = flat_eval(10000, {'depth': s, 'point': s}, {'depth': s, 'point': s}, compact=True)
    assert len(e) == 4 and e['eval/DifferSketching ordering accuracy (%)'] == 80.
