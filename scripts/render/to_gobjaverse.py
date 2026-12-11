"""Convert scripts/render/render_views.py outputs into G-Objaverse's on-disk layout, as one named render set.

Usage: python -m scripts.render.to_gobjaverse RENDERS_DIR --set NAME [--workers 8]
  RENDERS_DIR is OUT_DIR/fixed or OUT_DIR/fov of render_views.py; NAME (e.g. c2sfov, gobjfix) is the set,
  used as the dataset loader name, the raw folder (data/raw/NAME/<stem>/campos_512_v4/<view>/...) and
  the object-id prefix (NAME_<stem>; source id NAME/<stem>).

Per view writes <view>.png (flat grey headlight shading, RGBA, alpha = mask; inputs are drawings, so
textures are not needed), <view>_nd.exr (half float: normals in RGB, camera-z depth in A) and <view>.json
(OpenCV c2w columns + origin, plus focal_px_512: this view's focal length in pixels at 512 px, read by
sketch_depth.geometry.camera; official G-Objaverse files never carry it). Then indexes the object with
sketch_depth.source.prepare_object, which runs the same cross-view reprojection QC as G-Objaverse.
"""
import argparse
import json
import math
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2
import numpy as np
from PIL import Image

from sketch_depth.manifests import safe_id
from sketch_depth.source import prepare_object

ROOT = Path('data')
SIZE = 512


def convert(npz, name, root=ROOT):
    stem = Path(npz).stem
    oid = f'{name}_{stem}'
    safe_id(oid)
    if (Path(root) / 'index' / f'{oid}.json').exists():
        return oid, 'exists'
    z = np.load(npz)
    if z['depth'].shape[1:] != (SIZE, SIZE):
        raise ValueError(f'Expected {SIZE} px renders: {npz}')
    views = []
    for k in range(len(z['depth'])):
        v = f'{k:05d}'
        base = Path(root) / 'raw' / name / stem / 'campos_512_v4' / v
        base.mkdir(parents=True, exist_ok=True)
        depth, normal, c2w, K = z['depth'][k], z['normal'][k].astype(np.float32), z['c2w'][k], z['K'][k]
        if not (np.isclose(K[0, 0], K[1, 1]) and np.allclose(K[:2, 2], SIZE / 2)):
            raise ValueError('Expected square pixels and a centred principal point')
        mask = depth > 0
        y, x = np.indices(depth.shape)
        rays = np.stack([x - K[0, 2], y - K[1, 2], np.full(depth.shape, K[0, 0])], -1).astype(np.float32) @ c2w[:3, :3].T
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        shade = .2 + .75 * np.abs((normal * rays).sum(-1))
        rgba = np.zeros((*depth.shape, 4), np.uint8)
        rgba[..., :3] = np.round(255 * np.clip(shade, 0, 1) * .8)[..., None]
        rgba[..., 3] = 255 * mask
        Image.fromarray(rgba).save(base / f'{v}.png')
        nd = np.concatenate([normal[..., ::-1], depth[..., None]], -1).astype(np.float32)  # BGR order for cv2
        cv2.imwrite(str(base / f'{v}_nd.exr'), nd, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF])
        fov = 2 * math.atan(SIZE / 2 / float(K[0, 0]))
        meta = {'x': c2w[:3, 0].tolist(), 'y': c2w[:3, 1].tolist(), 'z': c2w[:3, 2].tolist(),
                'origin': c2w[:3, 3].tolist(), 'x_fov': fov, 'y_fov': fov, 'focal_px_512': float(K[0, 0]),
                'max_depth': 10.0, 'bbox': None, 'scale': None, 'offset': None,
                'source': f'scripts/render/render_views.py, set {name} (opencv c2w, z-up world)'}
        (base / f'{v}.json').write_text(json.dumps(meta))
        views.append(v)
    index = prepare_object(root, {'object_id': oid, 'source_id': f'{name}/{stem}', 'views': ';'.join(views)})
    ok = all(c['passes'] for c in index['pair_checks'].values())
    return oid, 'ok' if ok else 'qc_failed'


def safe_convert(npz, name, root=ROOT):
    try:
        return convert(npz, name, root)
    except Exception as e:  # logged; make_version excludes objects without a passing index
        return f'{name}_{Path(npz).stem}', f'error: {e!r}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('renders'); ap.add_argument('--set', required=True); ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args(); cv2.setNumThreads(1)
    safe_id(args.set)
    files = sorted(f for f in Path(args.renders).glob('*.npz') if not f.name.endswith('.partial.npz'))
    log = ROOT / 'render' / args.set / 'conversion.jsonl'; log.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with Pool(args.workers) as pool, log.open('a') as out:
        for oid, status in pool.imap_unordered(partial(safe_convert, name=args.set), files, chunksize=4):
            key = status.split(':')[0]
            counts[key] = counts.get(key, 0) + 1
            if status != 'exists':
                out.write(json.dumps({'object_id': oid, 'status': status}) + '\n'); out.flush()
    print(args.set, 'converted', len(files), counts, flush=True)


if __name__ == '__main__':
    main()
