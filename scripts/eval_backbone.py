"""Score a trained backbone depth model on the object-disjoint test split with the existing shape metrics."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/eval_backbone.py` as well as -m
from sketch_depth.backbone_train import load_checkpoint_model, predict
from sketch_depth.data import SketchDataset
from sketch_depth.model import device_for
from sketch_depth.shape_metrics import prepare_reference, measure_shape
from scripts.analyze_shape import summarize, METRICS


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial"); tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


def paired_vs_flat(records, flat):
    rng = np.random.default_rng(42); out = {}
    lookup = {r["object_id"]: r for r in flat}
    for metric in METRICS:
        delta = np.array([r[metric] - lookup[r["object_id"]][metric] for r in records
                          if r.get(metric) is not None and lookup[r["object_id"]].get(metric) is not None])
        if len(delta) < 2:
            continue
        boot = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(1)
        out[metric] = {"n": len(delta), "model_minus_flat_mean": float(delta.mean()), "bootstrap_object_95ci": np.quantile(boot, [.025, .975]).tolist()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", help="default: <run>/eval")
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--input-mode", help="Override the training input domain for a cross-domain check (labelled in results)")
    ap.add_argument("--sketch-dir")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = device_for(args.device)
    model, cfg, ckpt = load_checkpoint_model(args.checkpoint, device)
    out = Path(args.out or Path(args.checkpoint).parent / ("eval" if args.split == "test" else f"eval-{args.split}"))
    input_mode = args.input_mode or cfg["input_mode"]
    sketch_dir = args.sketch_dir or cfg["sketch_dir"]
    ds = SketchDataset(cfg["root"], cfg["dataset"], args.split, size=cfg["size"], views=1, input_mode=input_mode, sketch_dir=sketch_dir)
    signature = {"checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                 "dataset_hash": ds.info["version_hash"], "asset_hash": ds.asset_hash, "split": args.split, "input_mode": input_mode,
                 "sketch_dir": str(sketch_dir), "size": cfg["size"], "views": 1, "limit": args.limit,
                 "code_sha256": hashlib.sha256(Path("sketch_depth/shape_metrics.py").read_bytes()).hexdigest()}
    if (out / "evaluation-protocol.json").exists() and json.loads((out / "evaluation-protocol.json").read_text()) != signature:
        raise ValueError(f"{out} holds a different evaluation; choose a new --out")
    write(out / "evaluation-protocol.json", signature)
    label = ckpt["label"]; records, flat = [], []
    for i, sample in enumerate(ds):
        if args.limit is not None and i >= args.limit:
            break
        oid = sample["object_id"]; dest = out / "evaluation" / f"{oid}.json"
        ref = prepare_reference(sample["reference_depth"][0].numpy(), sample["point_masks"][0].numpy(), sample["intrinsics"][0].numpy(), oid)
        if dest.exists():
            r = json.loads(dest.read_text())
        else:
            depth = predict(model, sample["images"][:1], device, cfg["amp"])[0].numpy().astype(np.float64)
            try:
                m = measure_shape(depth, ref)
            except ValueError as e:
                m = {"error": str(e)}
            base = measure_shape(np.full_like(ref["depth"], np.median(ref["depth"][ref["mask"]])), ref)
            r = {"model": dict(object_id=oid, input_mode=input_mode, head=label, views=1, **m),
                 "flat": dict(object_id=oid, input_mode="flat", head="flat", views=0, **base)}
            arr = out / "outputs" / f"{oid}.npz"; arr.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(arr, input_image=sample["images"][0].numpy(), reference_depth=sample["reference_depth"][0].numpy(),
                                mask=sample["point_masks"][0].numpy(), predicted_depth=depth.astype(np.float32))
            write(dest, r)
        records.append(r["model"]); flat.append(r["flat"])
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(ds)} objects", flush=True)
    good = [r for r in records if "error" not in r]
    result = {"complete": args.limit is None and len(records) == len(ds), "objects": len(records), "failures": len(records) - len(good),
              "checkpoint": signature["checkpoint"], "label": label, "config": cfg, "parameter_counts": ckpt["parameter_counts"],
              "conventions": {"input": f"{input_mode} sketch of view 00000, {cfg['size']}px, single view",
                              "ordering": "20,000 deterministic reference pixel pairs per object; GT gap >1% of visible diagonal; ties wrong",
                              "depth_error": "reference-median scale alignment (oracle), AbsRel; not unaided metric depth",
                              "normals": "finite-difference normals from predicted depth lifted with REFERENCE intrinsics vs reference depth-derived normals; 5x5 stencil; silhouette and GT jump exclusions",
                              "units": "G-Objaverse rendering units", "flat_baseline": "GT-median constant depth plane, same protocol",
                              "test_set_status": "210 development objects previously inspected in the VGGT suite; object-disjoint from training/validation"},
              "groups": summarize(records + flat), "paired_vs_flat": paired_vs_flat(good, flat), "records": records, "flat_records": flat}
    write(out / "results.json", result)
    g = result["groups"].get(f"{input_mode}/{label}/1view", {})
    print(json.dumps({k: g.get(k, {}).get("mean") for k in ("ordering_accuracy", "absrel", "normal_mean_deg")}, indent=2))
    print("COMPLETE" if result["complete"] else "PARTIAL", out, flush=True)


if __name__ == "__main__":
    main()
