"""Paired bootstrap over DifferSketching 3D models: each arm vs a baseline run (depth head).

Usage: python3 scripts/bootstrap_vs_baseline.py DIR [BASELINE [ARM ...]], where DIR/<run>/samples/*.json are copies
of each run's differsketching/samples. Defaults: baseline E3-20k, arms A1-A5. Compare arms with a baseline trained
for the same number of updates (20k arms vs E3-20k, 50k arms vs E3's final checkpoint).
"""
import json, sys, glob, os
import numpy as np
root = sys.argv[1]
def load(run):
    rows = []
    for f in glob.glob(f'{root}/{run}/samples/*.json'):
        rows += json.load(open(f))
    return rows
def per_model(rows, split, metric):
    by = {}
    for r in rows:
        if r['head'] == 'depth' and r['split'] == split and r.get(metric) is not None:
            by.setdefault(r['model_key'], []).append(r[metric])
    return {k: np.mean(v) for k, v in by.items()}
BASE = sys.argv[2] if len(sys.argv) > 2 else 'E3-20k'
ARMS = sys.argv[3:] or ['A1', 'A2', 'A3', 'A4', 'A5']
base = load(BASE); rng = np.random.default_rng(0)
print(f'Baseline: {BASE}')
print('| Arm | Split | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |'); print('|---|---|---|---|---|')
for arm in ARMS:
    rows = load(arm)
    for split in ('selection', 'heldout'):
        cells = []
        for metric, scale in (('ordering_accuracy', 100), ('normal_mean_deg', 1), ('absrel', 1)):
            b, a = per_model(base, split, metric), per_model(rows, split, metric)
            keys = sorted(set(b) & set(a)); d = np.array([a[k] - b[k] for k in keys]) * scale
            boots = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5]); sig = '*' if lo > 0 or hi < 0 else ''
            fmt = '{:+.2f}' if metric != 'absrel' else '{:+.4f}'
            cells.append(f"{fmt.format(d.mean())} [{fmt.format(lo)}, {fmt.format(hi)}]{sig}")
        print(f'| {arm} | {split} ({len(keys)} models) | ' + ' | '.join(cells) + ' |')
