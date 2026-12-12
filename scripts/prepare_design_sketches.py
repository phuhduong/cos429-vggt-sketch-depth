"""Procedural design-sketch inputs (sketch_depth/design_sketch.py) as a frozen drawing cache.

Same cache format as Informative Drawings: one 518 px PNG per view, depth labels untouched.
Each drawing's randomness is seeded by its object/view key, so regeneration is exact.
Run sharded (--shard i --shards n) on CPU nodes, then once unsharded to verify and freeze versions.
"""
import argparse
import os
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from sketch_depth.design_sketch import design_sketch, object_bbox
from sketch_depth.geometry import camera, read_depth, transform, unproject
from sketch_depth.manifests import digest, load_version, save_version
from scripts.geometry_suite_arm import write

ROOT = Path(os.environ.get('GOBJ_ROOT', 'data'))  # GOBJ_ROOT=data20: a separate index for the V20 arm
RECIPE = {'name': 'design-sketch-v1', 'source_code_sha256': None,
          'input': 'True depth, object mask, camera, and the object bbox from all indexed views (0.5-99.5 pct of points)',
          'output': 'Grayscale ink on white, rendered at 512 px, INTER_AREA resize to 518, RGB replicated',
          'seed': 'numpy default_rng(sha256(object_id/view)[:16])', 'geometry_inputs': True,
          'note': 'Only the input image is synthetic; line opacity is random and depth-independent.'}


def seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def draw_object(args):
    oid, wanted, cache = args
    metas = [cache / f'{oid}/{v}.json' for v in wanted]
    if all(m.exists() and m.with_suffix('.png').exists() for m in metas):  # cached: skip geometry
        return {f'{oid}/{v}': json.loads(m.read_text()) for v, m in zip(wanted, metas)}
    index = json.loads((ROOT / 'index' / f'{oid}.json').read_text())
    views, out = {}, {}
    for v, rec in index['views'].items():
        K, c2w = camera(ROOT / rec['camera'], *rec['shape'])
        depth, mask = read_depth(ROOT / rec['depth'], c2w)
        views[v] = (rec, K, c2w, depth, mask)
    bbox = object_bbox([transform(unproject(d, K)[m], c) for _, K, c, d, m in views.values() if m.any()])
    for v in wanted:
        key = f'{oid}/{v}'
        path, meta = cache / f'{key}.png', cache / f'{key}.json'
        rec, K, c2w, depth, mask = views[v]
        if path.exists() and meta.exists():
            out[key] = json.loads(meta.read_text()); continue
        gray = design_sketch(depth, mask, K, c2w, bbox, np.random.default_rng(seed(key)))[..., 0]
        gray = cv2.resize(gray, (518, 518), interpolation=cv2.INTER_AREA)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.partial.png'); Image.fromarray(gray).save(tmp); tmp.replace(path)
        record = {'path': str(path.relative_to(ROOT)), 'sha256': digest(path.read_bytes()),
                  'source_sha256': rec['sha256']['rgb'], 'depth_sha256': rec['sha256']['depth'],
                  'bbox': [np.round(bbox[0], 5).tolist(), np.round(bbox[1], 5).tolist()]}
        write(meta, record); out[key] = record
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parents', nargs='+', required=True); ap.add_argument('--cache', default='data/generated/design-sketch-v1')
    ap.add_argument('--suffix', default='design-sketch'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--shard', type=int); ap.add_argument('--shards', type=int, default=1); ap.add_argument('--limit', type=int)
    args = ap.parse_args(); cv2.setNumThreads(1)
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    recipe = {**RECIPE, 'source_code_sha256': {p: digest(Path(p).read_bytes()) for p in
              ('sketch_depth/design_sketch.py',)}}  # pixels depend only on this file and the per-view seed
    jobs, parents = {}, {}
    for name in args.parents:
        rows, info = load_version(ROOT / 'datasets' / name); parents[name] = (rows, info)
        for row in rows:
            if row['split'] == 'excluded': continue
            for v in row['views'].split(';'):
                jobs.setdefault(row['object_id'], set()).add(f'{int(v):05d}')
    protocol = {'recipe': recipe, 'size': 518, 'parents': {n: i['version_hash'] for n, (_, i) in parents.items()},
                'objects': len(jobs), 'views': sum(map(len, jobs.values()))}
    plan = cache / 'protocol.json'
    if plan.exists() and json.loads(plan.read_text()) != protocol: raise ValueError('Generation protocol changed')
    write(plan, protocol)
    todo = [(oid, sorted(vs), cache) for oid, vs in sorted(jobs.items())]
    if args.shard is not None: todo = todo[args.shard::args.shards]
    todo = todo[:args.limit]
    records, started = {}, time.perf_counter()
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(draw_object, todo, chunksize=4)):
            records.update(out)
            if (i + 1) % 200 == 0: print(f'{i+1}/{len(todo)} objects {time.perf_counter()-started:.0f}s', flush=True)
    if args.shard is not None or args.limit is not None:
        print('SHARD/LIMIT done', len(records), 'drawings; not frozen', flush=True); return
    manifest = cache / 'manifest.json'
    write(manifest, {'recipe': recipe, 'size': 518, 'records': dict(sorted(records.items()))})
    spec = {'manifest': str(manifest.relative_to(ROOT)), 'sha256': digest(manifest.read_bytes())}
    for name, (rows, info) in parents.items():
        dest = ROOT / 'datasets' / f'{name}-{args.suffix}'
        metadata = {**info.get('metadata', {}), 'drawing_cache': spec, 'sketch_recipe': recipe}
        if dest.exists():
            existing, previous = load_version(dest)
            if existing != rows or previous['metadata'] != metadata: raise ValueError('Existing version differs')
        else:
            save_version(ROOT / 'datasets', dest.name, rows, parent=info['version_hash'], seed=info['seed'],
                         purpose=info['purpose'], metadata=metadata)
    print('COMPLETE design sketches', len(records), flush=True)


if __name__ == '__main__': main()
