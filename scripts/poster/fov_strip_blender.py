"""Blender (headless): one mesh from one direction at several fields of view, with the camera moved so the object
stays the same size (dolly zoom). Writes OUT.npz with depth, normal, K, c2w, fov per view.

    blender -b --factory-startup --python scripts/poster/fov_strip_blender.py -- MESH OUT.npz [FOV_DEG ...]
"""
import math
import sys
from pathlib import Path

import numpy as np

src = (Path(__file__).resolve().parents[1] / 'render' / 'render_views.py').read_text()
exec(compile(src[:src.index('\ndef main():')], 'render_views', 'exec'))  # helpers only; its main() renders whole sets

args = sys.argv[sys.argv.index('--') + 1:]
mesh, out = Path(args[0]), Path(args[1])
fovs = [math.radians(float(a)) for a in args[2:]] or [math.radians(a) for a in (15, 28, 42, 55)]
v, f = load(mesh)
bvh = BVHTree.FromPolygons([tuple(p) for p in v], [tuple(t) for t in f], all_triangles=True)
az, el, r = math.radians(40), math.radians(25), 1.7
direction = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
depth, normal, Ks, c2ws = [], [], [], []
for a in fovs:
    c2w = look_at(direction * r * math.tan(BASE_FOV / 2) / math.tan(a / 2))
    K = intrinsics(a)
    d, n = cast(bvh, c2w, K)
    depth.append(d); normal.append(n); Ks.append(K); c2ws.append(c2w)
np.savez_compressed(out, depth=np.stack(depth), normal=np.stack(normal), K=np.stack(Ks), c2w=np.stack(c2ws), fov=np.array(fovs))
print('wrote', out)
