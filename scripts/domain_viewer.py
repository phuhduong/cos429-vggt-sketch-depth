"""Train-vs-test viewer: the drawings the model trains on next to the human sketches it is tested on, with
per-image drawing statistics for each group. Writes one self-contained HTML file.

    PYTHONPATH=$PWD OPENCV_IO_ENABLE_OPENEXR=1 python -m scripts.domain_viewer --out tmp/domain-viewer.html [--n 48]

Test groups use only DifferSketching's selection split (the held-out split stays unseen) and OpenSketch's concept
drawings. Training groups are read through the training loader, so each tile is exactly what the model is fed.
Statistics are computed at the model's input size (518 px); ink = pixels darker than 200/255.
"""
import argparse
import base64
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

SIZE = 518
H_AUG = {'redraw': True, 'strokes': {'p': .7}, 'hatching': {'p': .4},
         'homography': {'p': .7, 'max_deg': 10, 'roll_deg': 10, 'zoom': [.85, 1.15], 'shift': .05}}
TRAIN = [  # (id, label, note, dataset, augment)
    ('gobj', 'G-Objaverse design sketch', 'E3: procedural design sketch of G-Objaverse renders, no augmentation.',
     'data/datasets/shape-adaptation-10k-v1-design-sketch', None),
    ('inf', 'G-Objaverse Informative Drawings', 'Same objects drawn by the Informative Drawings network (the first ablations, G4 style mix).',
     'data/datasets/shape-adaptation-10k-v1-informative-cuda', None),
    ('abo', 'ABO design sketch', 'Amazon Berkeley Objects (furniture, household), procedural design sketch.',
     'data/datasets/abo-v1-design-sketch', None),
    ('c2s', 'CAD2Sketch', 'CAD2Sketch concept sketches of CAD models (45 deg cameras).', 'data/datasets/cad2sketch-v1', None),
    ('gobjfov', 'G-Objaverse, varied FOV', 'F4 / H5: our re-render with field of view 15-55 deg.',
     'data/datasets/gobjfov-v1-design-sketch', None),
    ('haug', 'G-Objaverse + H-arm augmentations', 'What H1-H5 see: re-drawn, stroke perturbation, hatching, camera homography.',
     'data/datasets/shape-adaptation-10k-v1-design-sketch', H_AUG),
    ('novice', 'G-Objaverse + novice marks', 'H6: the H-arm augmentations plus outline gaps and stray strokes (shown on every tile).',
     'data/datasets/shape-adaptation-10k-v1-design-sketch', {**H_AUG, 'novice': {'p': 1.}}),
]
STATS = [  # (key, label, unit, what)
    ('ink', 'Ink coverage', '% of pixels', 'How much of the image is drawn on.'),
    ('width', 'Stroke width', 'px', 'Typical line thickness (2 x ink area / ink perimeter).'),
    ('dark', 'Ink darkness', '0-255', 'Mean grey level of the ink; lower is darker.'),
    ('extent', 'Drawing size', '% of image side', 'Longer side of the box around all ink.'),
    ('offset', 'Off-centre', '% of image side', 'Distance of the drawing centre from the image centre.'),
    ('parts', 'Separate strokes', 'count', 'Connected ink pieces of at least 8 px.'),
    ('object', 'Object size', '% of image side', 'Longer side of the true object box (needs ground truth).'),
    ('outline', 'Outline drawn', '% of true outline', 'True outline with ink within 3 px (needs ground truth).'),
    ('outside', 'Ink off the object', '% of ink', 'Ink more than 4 px outside the true object (needs ground truth).'),
    ('inside', 'Ink inside the object', '% of ink', 'Ink at least 4 px inside the outline: interior lines, hatching, construction lines.'),
    ('fov', 'Field of view', 'degrees', 'Camera field of view (fitted cameras for DifferSketching).'),
]


def stats(gray, mask=None, fov=None):
    ink = gray < 200
    out = {k: None for k, *_ in STATS}
    n = int(ink.sum())
    if n < 20:
        return out
    out['ink'] = 100 * n / ink.size
    contours, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out['width'] = 2 * n / max(sum(cv2.arcLength(c, True) for c in contours), 1)
    out['dark'] = float(gray[ink].mean())
    ys, xs = np.nonzero(ink)
    out['extent'] = 100 * max(xs.max() - xs.min(), ys.max() - ys.min()) / SIZE
    out['offset'] = 100 * math.hypot((xs.max() + xs.min()) / 2 - SIZE / 2, (ys.max() + ys.min()) / 2 - SIZE / 2) / SIZE
    _, _, cc, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    out['parts'] = int((cc[1:, cv2.CC_STAT_AREA] >= 8).sum())
    if mask is not None and mask.sum() > 100:
        m = mask.astype(np.uint8)
        my, mx = np.nonzero(m)
        out['object'] = 100 * max(mx.max() - mx.min(), my.max() - my.min()) / SIZE
        rim = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        near = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        out['outline'] = 100 * float(near[rim].mean())
        out['outside'] = 100 * float(ink[~cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)].sum()) / n
        out['inside'] = 100 * float(ink[cv2.erode(m, np.ones((9, 9), np.uint8)).astype(bool)].sum()) / n
    if fov is not None:
        out['fov'] = fov
    return out


def tile(rgb, px):
    ok, buf = cv2.imencode('.jpg', cv2.resize(rgb, (px, px), interpolation=cv2.INTER_AREA)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


def test_groups(n, n_stats, px, rng):
    from sketch_depth.opensketch import image_input
    protocol = json.loads(Path('data/differsketching/protocol.json').read_text())
    groups = []
    for expertise, label in (('novice', 'DifferSketching, novices'), ('professional', 'DifferSketching, professionals')):
        pool = [s for s in protocol['sketches'] if s['split'] == 'selection' and s['expertise'] == expertise]
        rng.shuffle(pool)
        rows, tiles = [], []
        for i, s in enumerate(pool[:n_stats]):
            view = protocol['views'][s['view_id']]
            rgb = (image_input(s['inputs']['stroke'], SIZE).transpose(1, 2, 0) * 255).round().astype(np.uint8)
            with np.load(view['geometry']) as z:
                mask = cv2.resize(z['mask'].astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            fov = 2 * math.degrees(math.atan(200 / view['K_400'][0][0]))
            rows.append(stats(rgb[..., 0], mask, fov))
            if i < n:
                tiles.append({'src': tile(rgb, px), 'cap': f"{s['category']} / {s['model']}"})
        groups.append({'id': 'ds-' + expertise, 'label': label, 'kind': 'test', 'rows': rows, 'tiles': tiles,
                       'note': 'Stroke-registered human sketches, selection split only. This is the benchmark input.'})
    files = sorted(Path('data/opensketch/raw').glob('sketches_json_*_viewpoint/*/*/view*_concept_opaque.png'))
    rng.shuffle(files)
    rows, tiles = [], []
    for i, f in enumerate(files[:n_stats]):
        rgb = (image_input(str(f), SIZE).transpose(1, 2, 0) * 255).round().astype(np.uint8)
        rows.append(stats(rgb[..., 0]))
        if i < n:
            tiles.append({'src': tile(rgb, px), 'cap': f'{f.parts[-3]} / {f.parts[-2]}'})
    groups.append({'id': 'opensketch', 'label': 'OpenSketch', 'kind': 'test', 'rows': rows, 'tiles': tiles,
                   'note': 'Designers\' concept drawings of 12 products, both viewpoints. No ground-truth mask, so mask-based rows are empty.'})
    return groups


def train_groups(n, n_stats, px, rng):
    from sketch_depth.data import open_dataset
    groups = []
    for gid, label, note, dataset, aug in TRAIN:
        if not Path(dataset).exists():
            print('skip (not on this machine):', dataset, flush=True)
            continue
        try:
            ds = open_dataset('data', dataset, 'train', training=True, verify=False, **({'augment': aug} if aug else {}))
        except Exception as e:
            print('skip (cannot open):', dataset, repr(e)[:160], flush=True)
            continue
        ds.epoch = 0
        idx = rng.sample(range(len(ds)), min(n_stats, len(ds)))
        rows, tiles = [], []
        for i, j in enumerate(idx):
            try:
                s = ds[j]
            except Exception as e:  # a missing file on this machine should not stop the page
                print('skip sample', gid, j, repr(e)[:120], flush=True)
                continue
            rgb = (s['images'][0].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
            mask = s['point_masks'][0].numpy().astype(bool)
            fov = 2 * math.degrees(math.atan(SIZE / 2 / float(s['intrinsics'][0][0, 0])))
            rows.append(stats(rgb[..., 0], mask, fov))
            if len(tiles) < n:
                tiles.append({'src': tile(rgb, px), 'cap': ds.rows[j]['object_id'][:28]})
        groups.append({'id': gid, 'label': label, 'kind': 'train', 'rows': rows, 'tiles': tiles, 'note': note})
        print(gid, len(rows), flush=True)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='tmp/domain-viewer.html')
    ap.add_argument('--n', type=int, default=48, help='tiles shown per group')
    ap.add_argument('--stats', type=int, default=300, help='images measured per group')
    ap.add_argument('--px', type=int, default=224)
    ap.add_argument('--seed', type=int, default=20261213)
    ap.add_argument('--page', default=str(Path(__file__).with_name('domain_viewer.html')))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    groups = test_groups(args.n, args.stats, args.px, rng) + train_groups(args.n, args.stats, args.px, rng)
    for g in groups:
        g['n'] = len(g['rows'])
        g['values'] = {k: [round(r[k], 2) for r in g['rows'] if r[k] is not None] for k, *_ in STATS}
        del g['rows']
    data = {'stats': [dict(zip(('key', 'label', 'unit', 'what'), s)) for s in STATS], 'groups': groups}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(Path(args.page).read_text().replace('/*DATA*/null', json.dumps(data)))
    Path(str(out) + '.stats.json').write_text(json.dumps({g['id']: g['values'] for g in groups}))
    print(out, f'{out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
