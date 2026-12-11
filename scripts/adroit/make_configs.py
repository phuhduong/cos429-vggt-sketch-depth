"""Write configs/adroit/*.json and the arm lists used by the overnight Slurm arrays.

All arms start from pretrained VGGT, LR 1e-5 unless stated, AdamW wd .01, batch 1,
clip 1, seed 20261207, one training view, final checkpoint reported. Arms on
`shape-adaptation-500-v1-informative-style1` reuse the Mac-generated drawings so they
are comparable with the Mac suites; scaling arms use one CUDA-generated drawing cache
for every dataset size.
"""
import json
from pathlib import Path

OUT = Path('configs/adroit')
D500 = 'data/datasets/shape-adaptation-500-v1-informative-style1'
CUDA = {500: 'data/datasets/shape-adaptation-500-v1-informative-cuda', 1000: 'data/datasets/shape-adaptation-1000-v1-informative-cuda',
        5000: 'data/datasets/shape-adaptation-5k-v1-informative-cuda', 10000: 'data/datasets/shape-adaptation-10k-v1-informative-cuda'}
LAST4 = [f'aggregator.{k}_blocks.{i}.*' for k in ('frame', 'global') for i in range(20, 24)]


def base(name, mode, **kw):
    heads = {'depth': ['depth_head.*'], 'point': ['point_head.*'], 'joint': ['depth_head.*', 'point_head.*'], 'camera': ['camera_head.*']}
    cfg = {'dataset': D500, 'root': 'data', 'runs': f'runs/adroit/{name}', 'mode': mode, 'trainable': heads[mode],
           'init': 'pretrained', 'size': 518, 'views': 1, 'epochs': 5, 'lr': 1e-05, 'grad_accum': 1, 'workers': 0,
           'device': 'cuda', 'seed': 20261207, 'wandb_mode': 'disabled', 'progress_every': 250, 'checkpoint_every': 250,
           'cpu_threads': 1, 'consistency_weight': 0, 'eval_views': [1, 2], 'input_mode': 'informative', 'save_best': False}
    cfg.update(kw)
    return name, cfg


SCHED = {'lr_schedule': 'warmup_cosine', 'warmup_fraction': 0.05, 'lr_floor': 1e-08}
ARMS = [
    # P3 reproduction of the Mac controls + A1 seeds
    base('depth', 'depth'), base('point', 'point'),
    *[base(f'{m}-seed{s - 20261206}', m, seed=s) for m in ('depth', 'point') for s in (20261208, 20261209)],
    # A2 recipe suite (schedule x confidence)
    *[base(f'{m}-schedule', m, **SCHED) for m in ('depth', 'point')],
    *[base(f'{m}-no-confidence', m, confidence_loss=False) for m in ('depth', 'point')],
    *[base(f'{m}-both', m, confidence_loss=False, **SCHED) for m in ('depth', 'point')],
    # C: recipes from the Canny geometry suite
    base('joint', 'joint'), base('joint-consistency', 'joint', consistency_weight=1.0),
    base('camera', 'camera', views=2), base('depth-mixed-views', 'depth', views='mixed'),
    # D: normal-error regression
    base('depth-grad2', 'depth', grad_weight=2.0), base('depth-normal', 'depth', normal_weight=1.0),
    base('depth-lr3e-06', 'depth', lr=3e-06),
    # E1: backbone unfreezing; E2: mixed Canny/Informative training
    base('depth-backbone-last4', 'depth', trainable=['depth_head.*', *LAST4]),
    base('depth-backbone-full', 'depth', trainable=['depth_head.*', 'aggregator.*'], lr=1e-06, checkpoint_every=0),
    base('depth-mixed-style', 'depth', canny_fraction=0.5),
    # B1: fixed 2,500 updates at every size; B2: 5 epochs (budget grows with data)
    *[base(f'{m}-n{n}-u2500', m, dataset=CUDA[n], epochs=max(1, -(-2500 // n)), **({} if n == 500 else {'max_updates': 2500}))
      for m in ('depth', 'point') for n in (500, 1000, 5000, 10000)],
    *[base(f'{m}-n{n}-e5', m, dataset=CUDA[n]) for m in ('depth', 'point') for n in (1000, 5000, 10000)],
]
# Separate queues: arms needing a full A100 or a long wall time; scaling arms wait for the 10k data.
BIG = {'depth-backbone-full', 'depth-backbone-last4'}
LONG = {'depth-n10000-e5', 'point-n10000-e5', 'depth-n5000-e5', 'point-n5000-e5'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for name, cfg in ARMS:
        (OUT / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n'); names.append(name)
    assert len(set(names)) == len(names)
    (OUT / 'baseline.json').write_text(json.dumps({**dict(ARMS)['depth'], 'runs': 'runs/adroit/baseline'}, indent=2) + '\n')
    scaling = [n for n in names if '-n' in n and ('-u2500' in n or '-e5' in n)]
    lists = {'now': ['baseline'] + [n for n in names if n not in scaling and n not in BIG],
             'big': sorted(BIG), 'scaling': [n for n in scaling if n not in LONG], 'scaling-long': sorted(LONG)}
    for key, values in lists.items():
        (OUT / f'arms-{key}.txt').write_text('\n'.join(values) + '\n')
        print(key, len(values))


if __name__ == '__main__':
    main()
