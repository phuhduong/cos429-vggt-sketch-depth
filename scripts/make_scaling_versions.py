"""Nested 5k training subset of shape-adaptation-10k-v1 (500 ⊂ 1k ⊂ 5k ⊂ 10k).

The 5k subset keeps all 1,000 objects of shape-adaptation-1000-v1 and adds the first
4,000 new training objects in the frozen seed-20261207 candidate order. Validation
and test rows are identical in every level; nothing depends on evaluation results.
"""
import json
from pathlib import Path
from sketch_depth.manifests import load_version, save_version

ROOT = Path('data')


def main():
    full, info = load_version(ROOT / 'datasets/shape-adaptation-10k-v1')
    base, _ = load_version(ROOT / 'datasets/shape-adaptation-1000-v1')
    order = {r['object_id']: i for i, r in enumerate(json.loads((ROOT / 'adaptation1000-preparation/plan.json').read_text())['candidates'])}
    old = {r['object_id'] for r in base if r['split'] == 'train'}
    new = sorted((r for r in full if r['split'] == 'train' and r['object_id'] not in old), key=lambda r: order[r['object_id']])
    keep = old | {r['object_id'] for r in new[:4000]}
    rows = [dict(r) if r['split'] != 'train' or r['object_id'] in keep else
            {**r, 'split': 'excluded', 'notes': 'Outside nested 5k training subset'} for r in full]
    assert sum(r['split'] == 'train' for r in rows) == 5000
    dest = ROOT / 'datasets/shape-adaptation-5k-v1'
    if dest.exists():
        existing, _ = load_version(dest); assert existing == sorted(rows, key=lambda r: r['object_id']); print('exists'); return
    save_version(dest.parent, dest.name, rows, parent=info['version_hash'], seed=20261207, purpose='pilot', metadata={
        'training_objects': 5000, 'validation_objects': 20, 'evaluation_objects': 210, 'nested_previous_training': 1000,
        'selection': 'All shape-adaptation-1000-v1 training objects plus the first 4000 new 10k training objects in candidate order.',
        'views': [0, 3, 1, 2]})
    print('FROZEN', dest)


if __name__ == '__main__':
    main()
