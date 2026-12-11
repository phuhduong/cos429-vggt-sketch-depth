"""Object-macro OpenSketch landmark accuracy (1 view): original drawings vs Informative-Drawings-translated."""
import json
from pathlib import Path
import numpy as np

MODELS = ['baseline', 'depth', 'depth-backbone-full', 'depth-n10000-e5', 'point', 'point-n10000-e5', 'depth-mixed-style']
HEAD = {'point': 'point', 'point-n10000-e5': 'point'}  # trained head for each arm; default depth
obj = {r['sample_id']: r['object_id'] for r in json.loads(Path('runs/adroit/baseline/human/protocol.json').read_text())['samples']}
objects = sorted(set(obj.values()))
rng = np.random.default_rng(0)


def per_object(path, head):
    s = json.loads(Path(path).read_text())['scores']
    by = {}
    for sid, v in s.items(): by.setdefault(obj[sid], []).append(v[head])
    return np.array([np.mean(by[o]) for o in objects])


def ci(d):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return np.percentile(b, [2.5, 97.5])


lines = ['| model | head | original | translated | translated − original [95% CI] | vs baseline, original | vs baseline, translated |', '|---|---|---|---|---|---|---|']
for m in MODELS:
    if not Path(f'output/opensketch-viz-id/{m}.json').exists(): continue
    for head in ('depth', 'point'):
        o = per_object(f'output/opensketch-orig/{m}.json', head); t = per_object(f'output/opensketch-viz-id/{m}.json', head)
        bo = per_object('output/opensketch-orig/baseline.json', head); bt = per_object('output/opensketch-viz-id/baseline.json', head)
        lo, hi = ci(t - o)
        mark = ' ←' if HEAD.get(m, 'depth') == head else ''
        lines.append(f'| {m}{mark} | {head} | {100*o.mean():.1f} | {100*t.mean():.1f} | {100*(t-o).mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | {100*(o-bo).mean():+.1f} | {100*(t-bt).mean():+.1f} |')
print('\n'.join(lines))
