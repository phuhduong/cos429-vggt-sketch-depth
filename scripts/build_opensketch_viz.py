"""Build a local HTML viewer of OpenSketch drawings, landmark pairs and per-model depth maps.

Inputs: frozen protocol, per-arm human/results.json (exact landmark predictions) and the compact
maps from scripts/opensketch_depthmaps.py in output/opensketch-viz/<model>.npz.
Open output/opensketch-viz/index.html in a browser.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import colormaps

OUT = Path('output/opensketch-viz')
MODELS = ['baseline', 'depth-backbone-full', 'depth-n10000-e5', 'point-n10000-e5', 'depth-mixed-style']
SIZE = 259


def object_region(xy, valid, grow=1.15):
    """Approximate object area: convex hull of annotated landmarks, grown about its centroid."""
    from scipy.spatial import ConvexHull
    from matplotlib.path import Path as MPath
    pts = np.asarray(xy)[np.asarray(valid)]
    hull = pts[ConvexHull(pts).vertices]
    c = pts.mean(0)
    hull = c + grow * (hull - c)
    g = (np.arange(SIZE) + .5) / SIZE
    X, Y = np.meshgrid(g, g)
    return MPath(hull).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(SIZE, SIZE)


def colorize(d, region):
    """Turbo, near = red, far = blue. Stretch from the object region only (2-98 pct), so the
    unsupervised background cannot set the colour range; background is faded."""
    d = d.astype(np.float32)
    ok = np.isfinite(d) & (d > 0)
    sel = ok & region if (ok & region).sum() > 50 else ok
    lo, hi = np.percentile(d[sel], [2, 98])
    t = 1 - np.clip((d - lo) / max(hi - lo, 1e-8), 0, 1)
    rgb = colormaps['turbo'](t)[..., :3]
    rgb[~region] = .35 * rgb[~region] + .65
    rgb = (rgb * 255).astype(np.uint8)
    rgb[~ok] = 0
    return Image.fromarray(rgb)


def main():
    protocol = json.loads(Path('runs/adroit/baseline/human/protocol.json').read_text())
    models = [m for m in MODELS if (OUT / f'{m}.npz').exists()]
    preds = {}
    for m in models:
        recs = json.loads(Path(f'runs/adroit/{m}/human/results.json').read_text())['records']
        preds[m] = {(r['sample_id'], r['head']): r for r in recs if r['views'] == 1}
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    maps = {m: np.load(OUT / f'{m}.npz') for m in models}
    samples = []
    for row in protocol['samples']:
        sid, lm = row['sample_id'], row['landmarks']
        with Image.open(row['images'][0]) as im:
            im.convert('RGB').resize((SIZE * 2, SIZE * 2), Image.Resampling.LANCZOS).save(OUT / 'img' / f'{sid}_sketch.jpg', quality=88)
        region = object_region(np.asarray(lm['xy']) / [lm['width'], lm['height']], lm['valid_landmarks'])
        entry = {'id': sid, 'object': row['object_id'], 'artist': row['artist'],
                 'xy': [[x / lm['width'], y / lm['height']] for x, y in lm['xy']],
                 'gt': lm['depth_restricted'], 'valid': lm['valid_landmarks'],
                 'a': lm['pair_a'], 'b': lm['pair_b'], 'sign': lm['pair_sign'], 'models': {}}
        for m in models:
            entry['models'][m] = {}
            for head in ('depth', 'point'):
                colorize(maps[m][f'{sid}/{head}'], region).save(OUT / 'img' / f'{sid}_{m}_{head}.png', optimize=True)
                r = preds[m][(sid, head)]
                entry['models'][m][head] = {'acc': r['ordering_accuracy'], 'z': r['predicted_landmark_depths']}
        samples.append(entry)
    data = {'models': models, 'samples': samples}
    html = (Path(__file__).parent / 'opensketch_viz_template.html').read_text()
    (OUT / 'index.html').write_text(html.replace('/*DATA*/null', json.dumps(data)))
    print('wrote', OUT / 'index.html', len(samples), 'sketches', models)


if __name__ == '__main__':
    main()
