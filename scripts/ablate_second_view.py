"""Second-view ablation for a fused multi-view checkpoint: view-0 metrics when the second view is the real
second sketch, absent, a wrong object's sketch, a copy of view 0, or a blank image. Usage:
  python scripts/ablate_second_view.py <best.pt> [limit] [--out output/multiview/second-view-ablation.json]"""
import sys, json, random, numpy as np, torch
from pathlib import Path
from sketch_depth.data import SketchDataset
from sketch_depth.multiview import load_multiview_checkpoint, predict_views
from sketch_depth.shape_metrics import prepare_reference, measure_shape
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("checkpoint"); ap.add_argument("limit", nargs="?", type=int); ap.add_argument("--out"); ap.add_argument("--dataset", default="data/datasets/shape-adaptation-500-v1"); ap.add_argument("--input-mode", default="prerendered"); ap.add_argument("--sketch-dir", default="data/sketches/informative-drawings-v1"); A = ap.parse_args()
ckpt, limit, out = A.checkpoint, A.limit, A.out
dev = torch.device("mps")
model = load_multiview_checkpoint(ckpt, dev)[0]
ds = SketchDataset("data", A.dataset, "test", training=False, views=2, size=518, input_mode=A.input_mode, sketch_dir=A.sketch_dir)
n = len(ds) if limit is None else limit
rng = random.Random(0); perm = list(range(n)); rng.shuffle(perm)
conds = {"real pair (view0+view3)": [], "view0 alone": [], "view0 + wrong object's view": [], "view0 + copy of view0": [], "view0 + blank white": []}
samples = [ds[i] for i in range(n)]
for i, s in enumerate(samples):
    ref = prepare_reference(s["reference_depth"][0].numpy(), s["point_masks"][0].numpy(), s["intrinsics"][0].numpy(), s["object_id"])
    v0, v1 = s["images"][0], s["images"][1]
    other = samples[perm[i]]["images"][1] if perm[i] != i else samples[(i + 1) % n]["images"][1]
    inputs = {"real pair (view0+view3)": torch.stack([v0, v1]), "view0 alone": v0[None], "view0 + wrong object's view": torch.stack([v0, other]),
              "view0 + copy of view0": torch.stack([v0, v0]), "view0 + blank white": torch.stack([v0, torch.ones_like(v0)])}
    for k, im in inputs.items():
        pred = predict_views(model, im, dev, True, fused=True)
        m = measure_shape(pred[0], ref); conds[k].append((m["ordering_accuracy"], m["absrel"]))
    if i % 30 == 0: print(i, flush=True)
print(f"\n{ckpt}  n={n}"); res = {}
for k, v in conds.items():
    a = np.array(v); res[k] = {"view0_ordering_accuracy": float(a[:, 0].mean()), "view0_absrel": float(a[:, 1].mean())}
    print(f"{k:32s} order {100*a[:,0].mean():5.1f}%  absrel {100*a[:,1].mean():5.2f}%")
if out:
    p = Path(out); d = json.loads(p.read_text()) if p.exists() else {}; d[ckpt] = {"objects": n, "conditions": res}; p.write_text(json.dumps(d, indent=2))
