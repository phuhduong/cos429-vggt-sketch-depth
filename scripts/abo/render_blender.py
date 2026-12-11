"""Blender (headless) geometry render of ABO .glb models in G-Objaverse conventions.

Run as: blender -b --factory-startup --python scripts/abo/render_blender.py -- OUT_DIR SEED GLB [GLB ...]

Per model writes OUT_DIR/<id>.npz with, for 4 views: camera-z depth (float32, 0 = background),
world normals of the hit face (float16), OpenCV c2w, K; plus a 4,096-point normalised surface
sample (for overlap matching against DifferSketching models). Depth comes from exact BVH ray
casting through pixel coordinates (x, y) with K's principal point at W/2, i.e. the inverse of
sketch_depth.geometry.unproject, so no render-pass convention is involved.

Conventions copied from G-Objaverse campos_512_v4: world z up; object centred with max extent 0.9;
fov 0.69115 rad at 512 px (f = 711.111); camera radius U(1.5, 2.0); elevation U(0, 45) deg;
four azimuths 90 deg apart with a random offset and +-15 deg jitter.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SIZE = 512
FOCAL = 1422.222 * SIZE / 1024


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise ValueError('no meshes')
    deps = bpy.context.evaluated_depsgraph_get()
    verts, faces, offset = [], [], 0
    for o in meshes:
        ev = o.evaluated_get(deps)
        m = ev.to_mesh()
        mw = np.array(o.matrix_world)
        v = np.array([tuple(x.co) for x in m.vertices], np.float64)
        v = v @ mw[:3, :3].T + mw[:3, 3]
        m.calc_loop_triangles()
        f = np.array([tuple(t.vertices) for t in m.loop_triangles], np.int64)
        if len(f):
            verts.append(v); faces.append(f + offset); offset += len(v)
        ev.to_mesh_clear()
    v = np.concatenate(verts); f = np.concatenate(faces)
    lo, hi = v.min(0), v.max(0)
    v = (v - (lo + hi) / 2) * (0.9 / max(hi - lo))
    return v, f


def surface_sample(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    idx = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return ((1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]).astype(np.float32)


def look_at(eye):
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, eye
    return c2w


def cast(bvh, c2w, K):
    y, x = np.indices((SIZE, SIZE))
    rays = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ np.linalg.inv(K).T  # camera, z = 1
    world = rays @ c2w[:3, :3].T
    origin = Vector(c2w[:3, 3])
    depth = np.zeros(len(rays), np.float32); normal = np.zeros((len(rays), 3), np.float32)
    for i, d in enumerate(world):
        loc, nrm, _, dist = bvh.ray_cast(origin, Vector(d / np.linalg.norm(d)))
        if loc is not None:
            depth[i] = dist / np.linalg.norm(rays[i])  # ray length -> camera-axis z
            normal[i] = nrm
    return depth.reshape(SIZE, SIZE), normal.reshape(SIZE, SIZE, 3)


def main():
    args = sys.argv[sys.argv.index('--') + 1:]
    out, seed, paths = Path(args[0]), int(args[1]), args[2:]
    out.mkdir(parents=True, exist_ok=True)
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]])
    for path in map(Path, paths):
        dest = out / f'{path.stem}.npz'
        if dest.exists():
            continue
        try:
            v, f = load(path)
            bvh = BVHTree.FromPolygons([tuple(p) for p in v], [tuple(t) for t in f], all_triangles=True)
            rng = np.random.default_rng([seed, int.from_bytes(path.stem.encode(), 'little') % (2 ** 63)])
            base = rng.uniform(0, 360)
            views = []
            for k in range(4):
                az = math.radians(base + 90 * k + rng.uniform(-15, 15))
                el = math.radians(rng.uniform(0, 45))
                r = rng.uniform(1.5, 2.0)
                eye = r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                c2w = look_at(eye)
                depth, normal = cast(bvh, c2w, K)
                views.append((depth, normal.astype(np.float16), c2w))
            tmp = out / f'{path.stem}.partial.npz'
            np.savez_compressed(tmp, depth=np.stack([x[0] for x in views]), normal=np.stack([x[1] for x in views]),
                                c2w=np.stack([x[2] for x in views]), K=K, points=surface_sample(v, f, 4096, rng),
                                faces=len(f), vertices=len(v))
            tmp.replace(dest)
            print('OK', path.stem, len(f), flush=True)
        except Exception as e:  # keep going; failures are listed and excluded
            (out / f'{path.stem}.failed').write_text(repr(e))
            print('FAIL', path.stem, repr(e), flush=True)


main()
