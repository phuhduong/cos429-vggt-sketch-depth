"""Render training samples under every G-series augmentation into a browsable page (index.html + img/, one drawing|depth image per tile).

    PYTHONPATH=$PWD OPENCV_IO_ENABLE_OPENEXR=1 python -m scripts.augment_viewer --out tmp/augment-viewer [--objects 10]
    open tmp/augment-viewer/index.html

Each object is pinned to one view, so the columns differ only by augmentation; the depth label shown beside each
drawing is exactly what the loss sees (after the homography, it is the recomputed depth).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sketch_depth.data import SketchDataset

DATASET = 'data/datasets/shape-adaptation-10k-v1-design-sketch'
INFORMATIVE = 'data/datasets/shape-adaptation-10k-v1-informative-cuda'
HOMOGRAPHY = {'p': 1., 'max_deg': 10, 'roll_deg': 10, 'zoom': [.85, 1.15], 'shift': .05}

# (id, name, what it does, augment dict, epochs shown). Probabilities are 1 here so every tile shows the effect;
# the training configs (configs/sketchdata/G*.json) apply most of them to a fraction of samples.
COLUMNS = [
    ('E3', 'No augmentation', 'The frozen design sketch E3 trains on: the same drawing of this view every epoch.', None, [0]),
    ('G1', 'Re-drawn every epoch', 'A new design sketch per epoch: different construction lines, wobble, overdraw and gaps.',
     {'redraw': True}, [0, 1, 2]),
    ('G2', 'Stroke perturbation', 'Thicker or thinner lines, 5-25% of strokes dropped, lighter pressure, slight blur.',
     {'strokes': {'p': 1.}}, [0, 1, 2]),
    ('G3', 'Camera-rotation homography', 'The camera turns up to 10 deg, rolls up to 10 deg, zooms 0.85-1.15x and shifts; '
     'the depth label is recomputed for the new camera.', {'homography': HOMOGRAPHY}, [0, 1, 2]),
    ('G4', 'Style mix', 'The Informative Drawings rendering of the same view replaces the design sketch.',
     {'style_mix': {'p': 1., 'version': INFORMATIVE}}, [0]),
    ('G5', 'Hatching', 'Shading strokes on the side facing away from a random light, from the true surface normals.',
     {'hatching': {'p': 1.}}, [0, 1, 2]),
    ('G6', 'All together', 'The G6 training mix: re-draw, then style mix 20%, hatching 40%, strokes 70%, homography 70%.',
     {'redraw': True, 'strokes': {'p': .7}, 'homography': {**HOMOGRAPHY, 'p': .7},
      'style_mix': {'p': .2, 'version': INFORMATIVE}, 'hatching': {'p': .4}}, [0, 1, 2, 3]),
]


def depth_image(depth, mask):
    out = np.full(depth.shape + (3,), 255, np.uint8)
    if mask.any():
        d = depth[mask]
        lo, hi = np.percentile(d, 1), np.percentile(d, 99)
        t = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        col = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        out[mask] = col[mask]
    return out


def save(path, rgb, size):
    w = round(size * rgb.shape[1] / rgb.shape[0])
    cv2.imwrite(str(path), cv2.resize(rgb, (w, size), interpolation=cv2.INTER_AREA)[..., ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 86])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=DATASET)
    ap.add_argument('--split', default='validation')
    ap.add_argument('--objects', type=int, default=10)
    ap.add_argument('--size', type=int, default=384, help='saved image size in pixels')
    ap.add_argument('--out', default='tmp/augment-viewer')
    ap.add_argument('--page', default=str(Path(__file__).with_name('augment_viewer.html')))
    args = ap.parse_args()
    out = Path(args.out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    datasets = {}
    for cid, _, _, aug, _ in COLUMNS:
        datasets[cid] = SketchDataset('data', args.dataset, args.split, training=True, verify=False, augment=aug)
    base = datasets['E3']
    objects = []
    for i, row in enumerate(base.rows[:args.objects]):
        views = row['views'].split(';')
        view = views[i % len(views)]
        pinned = {**row, 'views': view}
        obj = {'id': row['object_id'], 'view': f'{int(view):05d}', 'columns': []}
        for cid, name, what, aug, epochs in COLUMNS:
            ds = datasets[cid]
            ds.rows[i] = pinned
            tiles = []
            for e in epochs:
                ds.epoch = e
                s = ds[i]
                img = (s['images'][0].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
                dep = depth_image(s['depths'][0].numpy(), s['point_masks'][0].numpy())
                stem = f'{i:02d}-{cid}-e{e}'
                pair = np.concatenate([img, np.full((img.shape[0], 8, 3), 255, np.uint8), dep], axis=1)
                save(out / 'img' / f'{stem}.jpg', pair, args.size)  # drawing | depth label, one file per tile
                tiles.append({'epoch': e, 'img': f'img/{stem}.jpg'})
            obj['columns'].append({'id': cid, 'tiles': tiles})
        objects.append(obj)
        print(f'object {i + 1}/{args.objects}', flush=True)
    data = {'dataset': Path(args.dataset).name, 'split': args.split,
            'columns': [{'id': c, 'name': n, 'what': w} for c, n, w, _, _ in COLUMNS], 'objects': objects}
    page = Path(args.page).read_text().replace('/*DATA*/null', json.dumps(data))
    (out / 'index.html').write_text(page)
    print(out / 'index.html')


if __name__ == '__main__':
    main()
