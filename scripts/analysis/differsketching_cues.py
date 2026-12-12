"""Per-sketch depth-cue coverage on DifferSketching (stroke-registered) vs ordering accuracy, by expertise.

Usage: python scripts/analysis/differsketching_cues.py DIR   (DIR/G6/samples/*.json from benchmark_differsketching)
"""
import json, sys, glob, collections, numpy as np, cv2
from PIL import Image
p = json.load(open('data/differsketching/protocol.json'))
K = np.ones((3, 3), np.uint8)
feat = {}
def view_maps(vid):
    z = np.load(f'data/differsketching/views/{vid}.npz')
    m = z['mask'].astype(np.uint8); n = z['normals'].astype(np.float32)
    sil = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, K).astype(bool)
    dots = [(n[1:, :] * n[:-1, :]).sum(-1), (n[:, 1:] * n[:, :-1]).sum(-1)]
    crease = np.zeros(m.shape, bool)
    crease[1:, :] |= dots[0] < np.cos(np.deg2rad(30)); crease[:, 1:] |= dots[1] < np.cos(np.deg2rad(30))
    inner = cv2.erode(m, np.ones((9, 9), np.uint8)).astype(bool)
    crease &= inner
    return m.astype(bool), sil, crease, inner
cache = {}
for s in p['sketches']:
    vid = s['view_id']
    if vid not in cache: cache[vid] = view_maps(vid)
    m, sil, crease, inner = cache[vid]
    a = np.asarray(Image.open(s['inputs']['stroke']).convert('L').resize(m.shape[::-1], Image.BILINEAR), np.float32) / 255
    ink = a < .5
    near = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)  # within 3 px
    feat[s['sketch_id']] = dict(sil=near[sil].mean() if sil.any() else np.nan,
                                crease=near[crease].mean() if crease.sum() > 20 else np.nan,
                                interior=ink[inner].sum() / max(ink.sum(), 1),
                                outside=ink[~cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)].sum() / max(ink.sum(), 1))
rows = [r for f in glob.glob(f'{sys.argv[1]}/G6/samples/*.json') for r in json.load(open(f))
        if r['head'] == 'depth' and r['ordering_accuracy'] is not None]
for k in ('sil', 'crease', 'interior', 'outside'):
    print(f'{k:9s}', '  '.join(f"{e}: {100*np.nanmean([feat[r['sketch_id']][k] for r in rows if r['expertise'] == e]):.1f}%" for e in ('novice', 'professional')))
X = np.array([[1, r['expertise'] == 'professional'] + [feat[r['sketch_id']][k] for k in ('sil', 'crease', 'interior', 'outside')] for r in rows], float)
y = np.array([100 * r['ordering_accuracy'] for r in rows]); ok = ~np.isnan(X).any(1)
for cols, name in (([0, 1], 'expertise only'), ([0, 1, 2, 3, 4, 5], 'expertise + cue coverage')):
    b = np.linalg.lstsq(X[ok][:, cols], y[ok], rcond=None)[0]
    print(f'{name:26s} professional effect {b[1]:+.2f} points' + ('' if len(cols) == 2 else '; per +10% coverage: ' + ', '.join(f'{n} {c/10:+.2f}' for n, c in zip(('outline', 'crease', 'interior ink', 'outside ink'), b[2:]))))
print('sketches used', ok.sum(), 'of', len(rows))
