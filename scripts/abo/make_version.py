"""Freeze the ABO dataset version (abo-v1) after excluding DifferSketching's ABO models.

DifferSketching's 20 chairs and 13 lamps are ABO models (renamed ABO_chair_<n>, ABO_lamp_<n>), so they
must not be trained on. Their ABO ids are not released, so each is matched geometrically against all
rendered ABO chairs/lamps/light fixtures/stools: both sides normalised identically (bbox centre, max
extent 0.9), candidates prefiltered by sorted bbox extents (rotation invariant), then symmetric
Chamfer distance under the 24 axis-aligned rotations. The best match of every DifferSketching model is
excluded (with any other candidate within 1.5x of its distance), and the match table is saved for review.

Splits (by object, seed 20261207): 20 validation, 200 test, rest train; QC failures and overlaps excluded.
"""
import argparse
import os
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sketch_depth.differsketching import normalise, read_obj
from sketch_depth.manifests import save_version

ROOT = Path('data')
DS = ROOT / 'external/differsketching/raw/DifferSketching_Dataset'
TYPES = ('CHAIR', 'LAMP', 'LIGHT_FIXTURE', 'STOOL_SEATING', 'OTTOMAN', 'BENCH', 'HOME_FURNITURE_AND_DECOR', 'HOME')


def rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3)); R[range(3), perm] = signs
            if np.linalg.det(R) > 0: out.append(R)
    return out


def norm(points):
    lo, hi = points.min(0), points.max(0)
    return (points - (lo + hi) / 2) * (0.9 / max(hi - lo))


def sample_mesh(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    idx = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]


def chamfer(a, tree_b, b):
    return cKDTree(a).query(b)[0].mean() + tree_b.query(a)[0].mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--types', default=f"/scratch/network/{os.environ.get('USER', 'NETID')}/abo/meta/product_types.json")
    ap.add_argument('--shortlist', type=int, default=40); args = ap.parse_args()
    rng = np.random.default_rng(20261207)
    types = json.loads(Path(args.types).read_text())
    indices = {p.stem[4:]: json.loads(p.read_text()) for p in sorted((ROOT / 'index').glob('abo_*.json'))}
    cand = {m: norm(np.load(ROOT / 'abo/points' / f'{m}.npy'))[rng.choice(4096, 1024, replace=False)]
            for m in indices if types.get(m) in TYPES}
    ext = {m: np.sort(np.ptp(p, 0)) for m, p in cand.items()}
    ids = list(cand); E = np.stack([ext[m] for m in ids])
    trees = {m: cKDTree(cand[m]) for m in ids}
    R24 = rotations(); matches = []; excluded = {}
    for cat in ('Chair', 'Lamp'):
        for obj in sorted((DS / cat / 'obj').glob('ABO_*.obj')):
            v, f = read_obj(obj)
            q = norm(sample_mesh(normalise(v), f, 1024, rng))
            order = np.argsort(np.abs(E - np.sort(np.ptp(q, 0))).sum(1))[:args.shortlist]
            scores = sorted((min(chamfer(q @ R.T, trees[ids[i]], cand[ids[i]]) for R in R24), ids[i]) for i in order)
            best = scores[0][0]
            hit = [m for d, m in scores if d <= 1.5 * best]
            for m in hit: excluded[m] = f'DifferSketching overlap: {cat}/{obj.stem}'
            matches.append({'differsketching': f'{cat}/{obj.stem}', 'best': scores[0][1], 'chamfer': round(best, 5),
                            'second': round(scores[1][0], 5), 'excluded': hit, 'type': types[scores[0][1]]})
            print(matches[-1], flush=True)
    (ROOT / 'abo').mkdir(exist_ok=True)
    (ROOT / 'abo/differsketching_matches.json').write_text(json.dumps(matches, indent=1))
    rows = []
    for m, idx in indices.items():
        qc = all(c['passes'] for c in idx['pair_checks'].values())
        note = excluded.get(m) or ('' if qc else 'Reference geometry/overlap QC failed')
        rows.append({'object_id': f'abo_{m}', 'source_id': f'abo/{m}', 'category': types.get(m, '?'),
                     'split': 'excluded' if note else 'train', 'views': ';'.join(idx['views']), 'notes': note})
    usable = [r for r in rows if r['split'] == 'train']
    order = np.random.default_rng(20261207).permutation(len(usable))
    for k, i in enumerate(order[:220]): usable[i]['split'] = 'validation' if k < 20 else 'test'
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation', 'test', 'excluded')}
    save_version(ROOT / 'datasets', 'abo-v1', rows, parent=None, seed=20261207, purpose='heldout',
                 metadata={**counts, 'loader': 'abo', 'source': 'https://amazon-berkeley-objects.s3.amazonaws.com/index.html',
                           'licence': 'CC BY-NC 4.0', 'render': 'scripts/abo/render_blender.py (Blender 4.2.3, BVH ray cast)',
                           'dropped_types': ['RUG', 'WALL_ART'], 'differsketching_overlap': 'data/abo/differsketching_matches.json'})
    print('abo-v1', counts, flush=True)


if __name__ == '__main__':
    main()
