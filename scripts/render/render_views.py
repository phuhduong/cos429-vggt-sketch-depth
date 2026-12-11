"""Blender (headless) geometry renders with a fixed-FOV control and a field-of-view (dolly-zoom) variant.

Run as: blender -b --factory-startup --python scripts/render/render_views.py -- OUT_DIR SEED MESH [MESH ...]

MESH is a .glb/.gltf (imported with Blender's glTF importer, which maps glTF y-up to Blender z-up) or a
.obj read verbatim as z-up (CAD2Sketch meshes are z-up: their cameras use gluLookAt up=+z). Each mesh
is centred and scaled to max extent 0.9, as in G-Objaverse.

For each mesh, 4 camera directions are drawn once (seeded by SEED and the file stem): azimuths 90 deg
apart with a random offset and +-15 deg jitter, elevation U(0, 45) deg, base radius U(1.5, 2.0); these
are G-Objaverse campos_512_v4 conventions. Every direction is rendered twice:
  OUT_DIR/fixed/<stem>.npz  fov = 0.69115 rad (39.6 deg, G-Objaverse's), radius = base radius
  OUT_DIR/fov/<stem>.npz    fov ~ U(15, 55) deg per view, radius = base * tan(0.69115/2) / tan(fov/2)
The dolly zoom keeps the object's framing while changing perspective strength, so the two sets differ
only in field of view. Depth is camera-axis z from exact BVH ray casting through pixel (x, y) with the
principal point at W/2 (the inverse of sketch_depth.geometry.unproject); background depth is 0.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SIZE = 512
BASE_FOV = 0.691150367
FOV_RANGE = (math.radians(15), math.radians(55))


def read_obj(path):
    verts, faces = [], []
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith('v '):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(tok.split('/')[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces += [(idx[0], idx[j], idx[j + 1]) for j in range(1, len(idx) - 1)]
    return np.array(verts, np.float64), np.array(faces, np.int64)


def read_gltf(path):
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
    if not faces:
        raise ValueError('no triangles')
    return np.concatenate(verts), np.concatenate(faces)


def load(path):
    v, f = read_obj(path) if path.suffix.lower() == '.obj' else read_gltf(path)
    if not len(f):
        raise ValueError('no triangles')
    lo, hi = v.min(0), v.max(0)
    if max(hi - lo) <= 0:
        raise ValueError('degenerate mesh')
    return (v - (lo + hi) / 2) * (0.9 / max(hi - lo)), f


def look_at(eye):
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, eye
    return c2w


def intrinsics(fov):
    f = SIZE / 2 / math.tan(fov / 2)
    return np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]])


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


def save(dest, views, fovs, v, f):
    tmp = dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp, depth=np.stack([x[0] for x in views]), normal=np.stack([x[1] for x in views]),
                        c2w=np.stack([x[2] for x in views]), K=np.stack([intrinsics(a) for a in fovs]),
                        fov=np.array(fovs), faces=len(f), vertices=len(v))
    tmp.replace(dest)


def main():
    args = sys.argv[sys.argv.index('--') + 1:]
    out, seed, paths = Path(args[0]), int(args[1]), args[2:]
    for sub in ('fixed', 'fov'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for path in map(Path, paths):
        stem = path.parent.name if path.suffix.lower() == '.obj' else path.stem  # CAD2Sketch: <id>/shape_N.obj
        dests = {s: out / s / f'{stem}.npz' for s in ('fixed', 'fov')}
        if all(d.exists() for d in dests.values()):
            continue
        try:
            v, f = load(path)
            bvh = BVHTree.FromPolygons([tuple(p) for p in v], [tuple(t) for t in f], all_triangles=True)
            rng = np.random.default_rng([seed, int.from_bytes(stem.encode(), 'little') % (2 ** 63)])
            base = rng.uniform(0, 360)
            cams = []
            for k in range(4):
                az = math.radians(base + 90 * k + rng.uniform(-15, 15))
                el = math.radians(rng.uniform(0, 45))
                r = rng.uniform(1.5, 2.0)
                fov = rng.uniform(*FOV_RANGE)
                cams.append((np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]), r, fov))
            for sub in ('fixed', 'fov'):
                views, fovs = [], []
                for direction, r, fov in cams:
                    a = BASE_FOV if sub == 'fixed' else fov
                    radius = r if sub == 'fixed' else r * math.tan(BASE_FOV / 2) / math.tan(a / 2)
                    c2w = look_at(radius * direction)
                    depth, normal = cast(bvh, c2w, intrinsics(a))
                    views.append((depth, normal.astype(np.float16), c2w)); fovs.append(a)
                save(dests[sub], views, fovs, v, f)
            print('OK', stem, len(f), flush=True)
        except Exception as e:  # keep going; failures are listed and excluded
            (out / f'{stem}.failed').write_text(repr(e))
            print('FAIL', stem, repr(e), flush=True)


main()
