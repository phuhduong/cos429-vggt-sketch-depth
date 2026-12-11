"""Configs for the sketch-data experiments (docs/sketch-data-plan.md section 6).

Fixed in every arm: depth head + unfrozen backbone, lr 1e-6, seed 20261207, 50,000 updates,
one random view per object per step. Arms differ only in training data and masking.
Mask arms add the background-farther loss (weight 1.0) and the mask head (BCE weight 0.2).
"""
import json
import math
from pathlib import Path
from sketch_depth.manifests import load_version

OUT = Path('configs/sketchdata')
UPDATES = 50_000
D500 = 'data/datasets/shape-adaptation-500-v1-informative-style1'
SOURCES = {
    'c2s': ['data/datasets/cad2sketch-v1'],
    'gobj': ['data/datasets/shape-adaptation-10k-v1-design-sketch'],
    'abo': ['data/datasets/abo-v1-design-sketch'],
    'all': ['data/datasets/shape-adaptation-10k-v1-design-sketch', 'data/datasets/cad2sketch-v1',
            'data/datasets/abo-v1-design-sketch'],
}
# name: (source, mask, weighting). E9 = all sources, equal weight per source, mask setting chosen after E7/E8
# (set E9_MASK below from the selection-split result before generating it).
E9_MASK = None
ARMS = {'E1': ('c2s', False, 'objects'), 'E2': ('c2s', True, 'objects'),
        'E3': ('gobj', False, 'objects'), 'E4': ('gobj', True, 'objects'),
        'E5': ('abo', False, 'objects'), 'E6': ('abo', True, 'objects'),
        'E7': ('all', False, 'objects'), 'E8': ('all', True, 'objects')}
if E9_MASK is not None:
    ARMS['E9'] = ('all', E9_MASK, 'equal')
BASE = {'root': 'data', 'mode': 'depth', 'trainable': ['depth_head.*', 'aggregator.*'], 'init': 'pretrained',
        'size': 518, 'views': 1, 'lr': 1e-6, 'grad_accum': 1, 'workers': 0, 'device': 'cuda', 'seed': 20261207,
        'wandb_mode': 'disabled', 'progress_every': 500, 'checkpoint_every': 0, 'cpu_threads': 1,
        'consistency_weight': 0, 'save_best': False, 'max_updates': UPDATES}


def train_objects(versions):
    return sum(sum(r['split'] == 'train' for r in load_version(v)[0]) for v in versions)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (source, mask, weighting) in ARMS.items():
        versions = SOURCES[source]
        n = train_objects(versions)
        cfg = {**BASE, 'runs': f'runs/sketchdata/{name}', 'epochs': math.ceil(UPDATES / n)}
        if len(versions) == 1:
            cfg['dataset'] = versions[0]
        else:
            cfg.update(sources=versions, validation_dataset=versions[0], source_weighting=weighting)
        if mask:
            cfg.update(background_weight=1.0, mask_weight=0.2)
        (OUT / f'{name}.json').write_text(json.dumps(cfg, indent=2))
        print(name, source, 'mask' if mask else 'no mask', n, 'train objects', cfg['epochs'], 'epochs')
    # Evaluation-only config: the frozen 210-object G-Objaverse test set with Informative Drawings inputs.
    ev = {**BASE, 'dataset': D500, 'runs': 'runs/sketchdata/eval', 'epochs': 5, 'eval_views': [1, 2],
          'input_mode': 'informative'}
    (OUT / 'eval.json').write_text(json.dumps(ev, indent=2))
    Path(OUT / 'arms-stage1.txt').write_text('pretrained\nE1\nE2\n')


if __name__ == '__main__':
    main()
