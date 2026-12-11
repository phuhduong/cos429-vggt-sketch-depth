"""Convert Blender ABO renders (scripts/abo/render_blender.py) into G-Objaverse's on-disk format.

Writes data/raw/abo/<id>/campos_512_v4/<view>/{<view>.png, <view>.json, <view>_nd.exr} and the
usual data/index/abo_<id>.json via sketch_depth.source.prepare_object (same reprojection QC as
G-Objaverse). The RGB is a flat grey headlight shading of the geometry (ABO textures are not used;
our inputs are drawings, and Informative Drawings works from shading alone). Also keeps the
normalised surface sample at data/abo/points/<id>.npy for the DifferSketching overlap check.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2
import numpy as np
from PIL import Image

from sketch_depth.source import prepare_object

ROOT = Path('data')
FOV = 0.691150367


def convert(npz):
    mid = npz.stem
    oid = f'abo_{mid}'
    if (ROOT / 'index' / f'{oid}.json').exists():
        return oid, 'exists'
    z = np.load(npz)
    views = []
    for k in range(len(z['depth'])):
        v = f'{k:05d}'
        base = ROOT / 'raw' / 'abo' / mid / 'campos_512_v4' / v
        base.mkdir(parents=True, exist_ok=True)
        depth, normal, c2w = z['depth'][k], z['normal'][k].astype(np.float32), z['c2w'][k]
        mask = depth > 0
        y, x = np.indices(depth.shape)
        rays = np.stack([x - 256, y - 256, np.full_like(x, 711.111)], -1).astype(np.float32) @ c2w[:3, :3].T
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        shade = .2 + .75 * np.abs((normal * rays).sum(-1))
        rgba = np.zeros((*depth.shape, 4), np.uint8)
        rgba[..., :3] = np.round(255 * np.clip(shade, 0, 1) * .8)[..., None]
        rgba[..., 3] = 255 * mask
        Image.fromarray(rgba).save(base / f'{v}.png')
        nd = np.concatenate([normal[..., ::-1], depth[..., None]], -1).astype(np.float32)  # BGR order for cv2
        cv2.imwrite(str(base / f'{v}_nd.exr'), nd, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF])
        meta = {'x': c2w[:3, 0].tolist(), 'y': c2w[:3, 1].tolist(), 'z': c2w[:3, 2].tolist(),
                'origin': c2w[:3, 3].tolist(), 'x_fov': FOV, 'y_fov': FOV, 'max_depth': 5.0,
                'bbox': None, 'scale': None, 'offset': None,
                'source': 'ABO render, scripts/abo/render_blender.py (opencv c2w, z-up world)'}
        (base / f'{v}.json').write_text(json.dumps(meta))
        views.append(v)
    pts = ROOT / 'abo' / 'points' / f'{mid}.npy'
    pts.parent.mkdir(parents=True, exist_ok=True)
    np.save(pts, z['points'])
    index = prepare_object(ROOT, {'object_id': oid, 'source_id': f'abo/{mid}', 'views': ';'.join(views)})
    ok = all(c['passes'] for c in index['pair_checks'].values())
    return oid, 'ok' if ok else 'qc_failed'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('renders'); ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args(); cv2.setNumThreads(1)
    files = sorted(f for f in Path(args.renders).glob('*.npz') if not f.name.endswith('.partial.npz'))
    log = ROOT / 'abo' / 'conversion.jsonl'; log.parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool, log.open('a') as out:
        for oid, status in pool.imap_unordered(convert, files, chunksize=4):
            if status != 'exists':
                out.write(json.dumps({'object_id': oid, 'status': status}) + '\n'); out.flush()
    print('converted', len(files), flush=True)


if __name__ == '__main__':
    main()
