"""Build the DifferSketching evaluation protocol: fitted reference cameras + ray-cast depth per view.

Input : data/external/differsketching/raw/DifferSketching_Dataset/<Category>/{obj, mv-img, original_png,
        global_png, stroke_png, reg_png}
Output: data/differsketching/views/<view_id>.npz   (depth float32 + mask, 400 px, fitted camera)
        data/differsketching/protocol.json          (views, cameras, fit diagnostics, sketches, split)
Inputs per sketch: original (freehand), global (sketch-level registration), stroke (stroke-level).
Only views whose fitted silhouette matches the render (IoU >= 0.95 at 400 px) are kept.
Split by 3D model, stratified by category: ~1/3 'selection' (choose recipes), ~2/3 'heldout'.
"""
import argparse
import hashlib
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from sketch_depth.differsketching import (depth_and_normals, fit_camera, normalise, params_to_camera, read_obj)

RAW = Path('data/external/differsketching/raw/DifferSketching_Dataset')
OUT = Path('data/differsketching')
SIZE = 400
VIEW_NAME = re.compile(r'^(?P<model_idx>\d+)_(?P<view>\d+)_(?P<model>.+)\.png$')
SKETCH_NAME = re.compile(r'^(?P<person>[NP]\d+)_(?P<model_idx>\d+)_(?P<view>\d+)_(?P<model>.+)\.png$')
INPUTS = {'original': 'original_png', 'global': 'global_png', 'stroke': 'stroke_png'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_view(job):
    category, image = job
    m = VIEW_NAME.match(image.name)
    view_id = f"{category}__{image.stem}"
    dest = OUT / 'views' / f'{view_id}.npz'
    meta = OUT / 'views' / f'{view_id}.json'
    if meta.exists():
        return json.loads(meta.read_text())
    obj = RAW / category / 'obj' / f"{m['model']}.obj"
    v, f = read_obj(obj)
    v = normalise(v)
    rgb = np.asarray(Image.open(image).convert('RGB'))
    p, diag = fit_camera(v, f, rgb)
    K, R, eye = params_to_camera(p, SIZE)
    depth, normals, ok = depth_and_normals(v, f, K, R, eye, SIZE)
    record = {'view_id': view_id, 'category': category, 'model': m['model'], 'model_idx': int(m['model_idx']),
              'view': int(m['view']), 'image': str(image), 'image_sha256': sha(image), 'obj': str(obj), 'obj_sha256': sha(obj),
              'params': [float(x) for x in p], 'K_400': K.tolist(), 'R': R.tolist(), 'eye': eye.tolist(), 'fit': diag,
              'mask_pixels': int(ok.sum())}
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, depth=depth, mask=ok, normals=normals.astype(np.float16))
    record['geometry'] = str(dest)
    record['geometry_sha256'] = sha(dest)
    meta.write_text(json.dumps(record, indent=1))
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--min-iou', type=float, default=.95)
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--shard', type=int, help='fit only views shard::shards (no protocol); rerun unsharded to assemble')
    ap.add_argument('--shards', type=int, default=1)
    args = ap.parse_args()
    jobs = [(c.name, img) for c in sorted(RAW.iterdir()) if c.is_dir()
            for img in sorted((c / 'mv-img').glob('*.png')) if VIEW_NAME.match(img.name)][:args.limit]
    if args.shard is not None:
        jobs = jobs[args.shard::args.shards]
    views = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rec in enumerate(pool.map(fit_view, jobs)):
            views.append(rec)
            if (i + 1) % 20 == 0:
                print(f'{i + 1}/{len(jobs)} views fitted', flush=True)
    kept = {v['view_id']: v for v in views if v['fit']['iou_400'] >= args.min_iou}
    rejected = sorted((v['view_id'], round(v['fit']['iou_400'], 3)) for v in views if v['view_id'] not in kept)
    if args.limit or args.shard is not None:
        print('LIMITED/SHARD', len(kept), 'kept; rejected', rejected); return
    # Split by 3D model, stratified by category.
    models = sorted({(v['category'], v['model']) for v in kept.values()})
    rng = random.Random(args.seed)
    split = {}
    for cat in sorted({c for c, _ in models}):
        ms = [m for c, m in models if c == cat]
        rng.shuffle(ms)
        for i, m in enumerate(ms):
            split[(cat, m)] = 'selection' if i < round(len(ms) / 3) else 'heldout'
    sketches, missing = [], 0
    for cat in sorted({c for c, _ in models}):
        for png in sorted((RAW / cat / 'stroke_png').glob('*.png')):
            m = SKETCH_NAME.match(png.name)
            if not m:
                continue
            view_id = f"{cat}__{m['model_idx']}_{m['view']}_{m['model']}"
            if view_id not in kept:
                missing += 1; continue
            files = {k: str(RAW / cat / d / png.name) for k, d in INPUTS.items()}
            if not all(Path(p).exists() for p in files.values()):
                missing += 1; continue
            sketches.append({'sketch_id': f'{cat}__{png.stem}', 'view_id': view_id, 'category': cat, 'model': m['model'],
                             'person': m['person'], 'expertise': 'professional' if m['person'][0] == 'P' else 'novice',
                             'split': split[(cat, m['model'])], 'inputs': files,
                             'sha256': {k: sha(p) for k, p in files.items()}})
    protocol = {'protocol_version': 1, 'source': 'https://chufengxiao.github.io/DifferSketching/',
                'licence': 'non-commercial research only',
                'views': kept, 'rejected_views': rejected, 'sketches': sketches, 'unmatched_sketches': missing,
                'split': {'unit': '3D model, stratified by category', 'seed': args.seed,
                          'selection_models': sum(s == 'selection' for s in split.values()),
                          'heldout_models': sum(s == 'heldout' for s in split.values())},
                'inputs': {'original': 'freehand drawing', 'global': 'sketch-level registration (one similarity transform)',
                           'stroke': 'stroke-level registration (one similarity transform per stroke); default input'},
                'geometry': f'camera fitted to the reference render (silhouette IoU >= {args.min_iou} at {SIZE} px, shading '
                            'tie-break for front/back), depth ray-cast from the model',
                'overlap_notes': ['Chair and Lamp models are ABO models: exclude them from ABO training',
                                  'Industrial_Component OS_bumps is the OpenSketch "bumps" object']}
    dest = OUT / 'protocol.json'
    if dest.exists() and json.loads(dest.read_text()) != protocol:
        raise ValueError('Refusing to change the frozen DifferSketching protocol')
    dest.write_text(json.dumps(protocol, indent=1))
    print('views kept', len(kept), 'rejected', len(rejected), 'sketches', len(sketches), 'unmatched', missing,
          protocol['split'])


if __name__ == '__main__':
    main()
