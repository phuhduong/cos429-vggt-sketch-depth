"""Convert the CAD2Sketch release into a frozen dataset version with ray-cast depth.

Input : data/external/cad2sketch/raw/<object>/{shape_<n>.obj, <theta>_<phi>_<radius>/training_data/*.png}
Output: data/cad2sketch/geometry/<object>/<view>.npz  (depth float32, normals float16; 256x256)
        data/cad2sketch/index/c2s-<object>.json       (K, camera, files, checksums, agreement check)
        data/datasets/cad2sketch-v1/                  (frozen split: test 200 / validation 20 / rest train)
A view is kept only if our rendering matches the published normal map (mask IoU >= 0.98,
median interior normal angle <= 2 deg).
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sketch_depth.cad2sketch import (STYLES, VIEW, camera, check_view, decode_normals, last_mesh, raycast_depth,
                                     read_obj)
from sketch_depth.manifests import digest, save_version

ROOT = Path('data')
RAW = ROOT / 'external/cad2sketch/raw'
OUT = ROOT / 'cad2sketch'


def convert(folder):
    folder = Path(folder)
    oid = f'c2s-{folder.name}'
    try:
        v, f = read_obj(last_mesh(folder))
    except ValueError as e:
        return oid, None, str(e)
    views, rejected = {}, []
    for k, vf in enumerate(sorted(p for p in folder.iterdir() if p.is_dir() and VIEW.match(p.name))):
        name = vf.name
        normal_png = vf / 'training_data' / f'normal_{name}.png'
        if not normal_png.exists():
            rejected.append((name, 'no normal map')); continue
        theta, phi, radius = map(float, VIEW.match(name).groups())
        K, R, eye = camera(v, theta, phi, radius)
        depth = raycast_depth(v, f, K, R, eye)
        normals, valid = decode_normals(normal_png)
        check = check_view(depth, normals, valid, K)
        if check['mask_iou'] < .98 or check['median_normal_deg'] > 2 or check['pixels'] < 500:
            rejected.append((name, check)); continue
        geo = OUT / 'geometry' / folder.name / f'{name}.npz'
        geo.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(geo, depth=depth, normals=normals.astype(np.float16))
        files = {'geometry': str(geo.relative_to(ROOT))}
        for style, pattern in STYLES.items():
            png = vf / 'training_data' / pattern.format(v=name)
            if png.exists():
                files[style] = str(png.relative_to(ROOT))
        views[str(len(views))] = {'folder': name, 'theta': theta, 'phi': phi, 'radius': radius,
                                  'K': K.tolist(), 'R_world_to_cam': R.tolist(), 'eye': eye.tolist(),
                                  'files': files, 'sha256': {k2: digest((ROOT / p).read_bytes()) for k2, p in files.items()},
                                  'check': check}
    if not views:
        return oid, None, f'no accepted views: {rejected}'
    index = {'object_id': oid, 'source_id': f'cad2sketch/{folder.name}', 'mesh': str(last_mesh(folder).relative_to(ROOT)),
             'faces': int(len(f)), 'views': views, 'rejected_views': rejected}
    (OUT / 'index').mkdir(parents=True, exist_ok=True)
    (OUT / 'index' / f'{oid}.json').write_text(json.dumps(index, indent=1))
    return oid, index, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--seed', type=int, default=20261207)
    args = ap.parse_args()
    folders = sorted(p for p in RAW.iterdir() if p.is_dir())[:args.limit]
    done, failures = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (oid, index, err) in enumerate(pool.map(convert, folders, chunksize=4)):
            (done if index else failures).append((oid, index or err))
            if (i + 1) % 200 == 0:
                print(f'{i + 1}/{len(folders)} objects, {len(failures)} failed', flush=True)
    (OUT / 'conversion.json').write_text(json.dumps({'objects': len(folders), 'converted': len(done),
                                                     'failures': dict(failures)}, indent=1))
    if args.limit:
        print('LIMITED: no dataset version written', len(done), 'converted'); return
    rows = [{'object_id': oid, 'source_id': idx['source_id'], 'category': 'cad2sketch',
             'views': ';'.join(sorted(idx['views'], key=int)), 'notes': ''} for oid, idx in done]
    order = sorted(r['object_id'] for r in rows)
    random.Random(args.seed).shuffle(order)
    split = {oid: 'test' if i < 200 else 'validation' if i < 220 else 'train' for i, oid in enumerate(order)}
    for r in rows:
        r['split'] = split[r['object_id']]
    meta = {'loader': 'cad2sketch', 'index': 'cad2sketch/index', 'label_kind': 'depth',
            # All five released drawing styles; see sketch_depth/cad2sketch.py. Four of them copy
            # OpenSketch first-view strokes, so OpenSketch view-1 results are contaminated.
            'styles': ['npr', 'professional3', 'baseline0', 'baseline1', 'baseline1_clean'],
            'opensketch_contamination': 'stroke library from OpenSketch first-view concept sketches',
            'source': 'https://repo-sam.inria.fr/d3/cad2sketch/cad2sketch_dataset.gz',
            'depth': 'ray-cast from the final mesh with the release camera (fovy 45, 256 px)',
            'split': {'test': 200, 'validation': 20, 'seed': args.seed}}
    dest = save_version(ROOT / 'datasets', 'cad2sketch-v1', rows, seed=args.seed, purpose='heldout', metadata=meta)
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation', 'test')}
    print('wrote', dest, counts, 'views', sum(len(idx['views']) for _, idx in done), 'failures', len(failures))


if __name__ == '__main__':
    main()
