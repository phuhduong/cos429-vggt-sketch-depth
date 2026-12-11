"""Multi-POV evaluation: score a checkpoint on 1, 2 or 4 sketches of every test object.

Single-view checkpoints (runs/backbones) are applied to each view independently; multi-view
checkpoints (runs/multiview) fuse the views. Per-view shape metrics use the existing
shape_metrics protocol; cross-view consistency warps predictions between views with the GT
cameras via the repository's reprojection_check.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch_depth.backbone_train import load_checkpoint_model
from sketch_depth.data import SketchDataset
from sketch_depth.model import device_for
from sketch_depth.multiview import cross_view_consistency, gt_consistency, is_multiview_checkpoint, load_multiview_checkpoint, predict_views
from sketch_depth.shape_metrics import prepare_reference, measure_shape

KEYS = ["ordering_accuracy", "absrel", "normal_mean_deg"]


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial"); tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


def ci(values, draws=2000, seed=42):
    x = np.array([v for v in values if v is not None], dtype=float)
    if len(x) < 2:
        return {"n": len(x), "mean": float(x.mean()) if len(x) else None}
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(len(x), size=(draws, len(x)))].mean(1)
    return {"n": len(x), "mean": float(x.mean()), "bootstrap_object_95ci": np.quantile(boot, [.025, .975]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--views", type=int, default=2, choices=[1, 2, 3, 4])
    ap.add_argument("--out", help="default: <run>/eval-mv<views>"); ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--limit", type=int); ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = device_for(args.device)
    fused = is_multiview_checkpoint(args.checkpoint)
    model, cfg, ckpt = (load_multiview_checkpoint if fused else load_checkpoint_model)(args.checkpoint, device)
    mode = "fused" if fused else "independent"
    out = Path(args.out or Path(args.checkpoint).parent / f"eval-mv{args.views}" + ("" if args.split == "test" else f"-{args.split}"))
    ds = SketchDataset(cfg["root"], cfg["dataset"], args.split, size=cfg["size"], views=args.views, input_mode=cfg["input_mode"], sketch_dir=cfg["sketch_dir"])
    signature = {"checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                 "dataset_hash": ds.info["version_hash"], "asset_hash": ds.asset_hash, "split": args.split, "views": args.views, "mode": mode,
                 "size": cfg["size"], "limit": args.limit, "code_sha256": hashlib.sha256(Path("sketch_depth/multiview.py").read_bytes()).hexdigest()}
    if (out / "evaluation-protocol.json").exists() and json.loads((out / "evaluation-protocol.json").read_text()) != signature:
        raise ValueError(f"{out} holds a different evaluation; choose a new --out")
    write(out / "evaluation-protocol.json", signature)
    label = ckpt["label"]; records = []
    for i, sample in enumerate(ds):
        if args.limit is not None and i >= args.limit:
            break
        oid = sample["object_id"]; dest = out / "evaluation" / f"{oid}.json"
        if dest.exists():
            r = json.loads(dest.read_text())
        else:
            pred = predict_views(model, sample["images"], device, cfg["amp"], fused=fused)
            per_view = []
            for v in range(args.views):
                ref = prepare_reference(sample["reference_depth"][v].numpy(), sample["point_masks"][v].numpy(), sample["intrinsics"][v].numpy(), oid)
                try:
                    m = measure_shape(pred[v], ref)
                except ValueError as e:
                    m = {"error": str(e)}
                per_view.append({"view_id": sample["view_ids"][v], **{k: m.get(k) for k in KEYS}, **({"error": m["error"]} if "error" in m else {})})
            r = {"object_id": oid, "label": label, "mode": mode, "views": args.views, "view_ids": sample["view_ids"], "per_view": per_view,
                 **{f"view0_{k}": per_view[0].get(k) for k in KEYS},
                 **{f"mean_{k}": float(np.mean([p[k] for p in per_view if p.get(k) is not None])) if any(p.get(k) is not None for p in per_view) else None for k in KEYS}}
            if args.views > 1:
                r["consistency_shared_scale"] = cross_view_consistency(pred, sample, "shared")
                r["consistency_per_view_scale"] = cross_view_consistency(pred, sample, "per_view")
                r["gt_consistency"] = gt_consistency(sample)
            arr = out / "outputs" / f"{oid}.npz"; arr.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(arr, input_images=sample["images"].numpy(), reference_depth=sample["reference_depth"].numpy(),
                                mask=sample["point_masks"].numpy(), predicted_depth=pred.astype(np.float32))
            write(dest, r)
        records.append(r)
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(ds)} objects", flush=True)
    summary = {f"view0_{k}": ci([r[f"view0_{k}"] for r in records]) for k in KEYS}
    summary.update({f"mean_{k}": ci([r[f"mean_{k}"] for r in records]) for k in KEYS})
    if args.views > 1:
        for key in ("consistency_shared_scale", "consistency_per_view_scale", "gt_consistency"):
            for m in ("median_relative_depth_error", "fraction_within_2pct"):
                summary[f"{key}/{m}"] = ci([r[key][m] for r in records])
    result = {"complete": args.limit is None and len(records) == len(ds), "objects": len(records), "label": label, "mode": mode, "views": args.views,
              "failures": sum(any("error" in p for p in r["per_view"]) for r in records), "checkpoint": signature["checkpoint"], "config": cfg,
              "parameter_counts": ckpt["parameter_counts"],
              "conventions": {"input": f"{args.views} Informative-Drawings sketch view(s) of each object in dataset view order (00000;00003;00001;00002), {cfg['size']}px",
                              "mode": "independent = single-view model applied to each view separately; fused = MultiViewDepthNet joint prediction",
                              "per_view_metrics": "existing shape_metrics protocol per view (20k fixed pairs, reference-median AbsRel, depth-derived normals)",
                              "consistency": "predicted depth of view a, median-scaled (shared: view-0 scale for all views; per_view: own scale), unprojected with reference intrinsics, warped to view b with GT cameras and compared with the prediction there (reprojection_check; occluded pixels excluded); mean over ordered view pairs",
                              "gt_consistency": "same check on the reference depths (ceiling)"},
              "summary": summary, "records": records}
    write(out / "results.json", result)
    print(json.dumps({k: v.get("mean") for k, v in summary.items()}, indent=2))
    print("COMPLETE" if result["complete"] else "PARTIAL", out, flush=True)


if __name__ == "__main__":
    main()
