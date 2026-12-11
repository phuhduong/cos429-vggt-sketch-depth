# AI-generated implementation.
import json
import time
from pathlib import Path
import numpy as np
import torch

from .data import SketchDataset
from .geometry import evaluate_geometry, unproject
from .manifests import load_version


@torch.inference_mode()
def predict(model, sample, device):
    model.eval()
    images = sample["images"].unsqueeze(0).to(device)
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    captured = {}
    hook = None
    if hasattr(model, "mask_head"):
        # Reuse the aggregator output of the normal forward pass for the extra mask head.
        hook = model.aggregator.register_forward_hook(lambda m, i, o: captured.setdefault("agg", o))
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled):
            out = model(images)
            if hook is not None:
                tokens, start = captured["agg"]
                with torch.autocast(device_type=device.type, enabled=False):
                    out["mask_prob"] = torch.sigmoid(model.mask_head(tokens, start, images.shape[-2], images.shape[-1]))
    finally:
        if hook is not None:
            hook.remove()
    return {k: v.float().cpu().numpy()[0] for k, v in out.items() if torch.is_tensor(v)}


def score_sample(pred, sample, protocol, source="depth", oracle_intrinsics=False):
    if source == "point":
        points = pred["world_points"][0]
        depth = points[..., 2]  # Output coordinates are anchored at first camera.
    else:
        depth = pred["depth"][0, ..., 0]
        if oracle_intrinsics:
            k = sample["intrinsics"][0].numpy()
        else:
            from .model import upstream
            upstream()
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            _, intr = pose_encoding_to_extri_intri(torch.from_numpy(pred["pose_enc"])[None], sample["images"].shape[-2:])
            k = intr[0, 0].numpy()
        points = unproject(depth, k)
    result = evaluate_geometry(depth, points, sample["reference_depth"][0].numpy(),
                               sample["reference_points"][0].numpy(), sample["point_masks"][0].numpy(), protocol)
    return {**result, "object_id": sample["object_id"], "views": len(sample["view_ids"]),
            "view_ids": sample["view_ids"], "source": source,
            "intrinsics": "oracle_gt" if oracle_intrinsics and source == "depth" else "predicted" if source == "depth" else "not_used"}


def summarize(records):
    groups = {}
    for r in records:
        key = f"{r['source']}/{r['protocol']}/{r['views']}view"
        groups.setdefault(key, []).append(r)
    result = {}
    for key, rows in groups.items():
        failed = [r for r in rows if "error" in r]
        good = [r for r in rows if "error" not in r]
        # Failure invalidates the aggregate, rather than removing hard objects silently.
        result[key] = {"objects": len(rows), "failures": len(failed),
                       **{m: float(np.mean([r[m] for r in good])) if good and not failed else None
                          for m in ("absrel", "rmse_render_units", "point_l2_render_units")}}
        if good:
            values=np.array([r["absrel"] for r in good])
            result[key].update({"valid_objects":len(good), "min_absrel_valid":float(values.min()),
                               "max_absrel_valid":float(values.max()),"median_absrel_valid":float(np.median(values)),
                               "q1_absrel_valid":float(np.quantile(values,.25)),"q3_absrel_valid":float(np.quantile(values,.75)),
                               "min_object_id":min(good,key=lambda r:r['absrel'])['object_id'],
                               "max_object_id":max(good,key=lambda r:r['absrel'])['object_id']})
    return result


def evaluate(model, root, version, device, outdir=None, split="test", size=518, k=10, oracle_intrinsics=False, input_mode="sketch", view_counts=(1,2)):
    if input_mode not in ("sketch", "rgb"):
        raise ValueError("input_mode must be sketch or rgb")
    if not view_counts or any(v not in (1,2,3,4) for v in view_counts) or len(set(view_counts))!=len(view_counts):
        raise ValueError("view_counts must contain unique values from 1 through 4")
    rows, info = load_version(version)
    if not any(r["split"] == split for r in rows):
        raise ValueError(f"Dataset has no {split} objects")
    records, snapshots, timings, baselines = [], [], [], []
    hashes = {}
    for views in view_counts:
        dataset = SketchDataset(root, version, split, size=size, views=views)
        hashes[str(views)] = dataset.asset_hash
        for sample in dataset:
            if views == 1:
                reference = sample["reference_depth"][0].numpy()[sample["point_masks"][0].numpy()]
                baseline_error = float(np.mean(np.abs(np.median(reference) - reference) / reference))
                baselines.append({"object_id": sample["object_id"], "constant_median_depth_absrel": baseline_error})
            original_sketch = sample["images"][0].numpy()
            if input_mode == "rgb":
                sample["images"] = torch.from_numpy(sample["rgb"].transpose(0, 3, 1, 2).copy()).float() / 255
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            pred = predict(model, sample, device)
            elapsed = time.perf_counter() - started  # predict copies results to CPU, synchronizing completion.
            timing = {"object_id": sample["object_id"], "views": views, "seconds": elapsed}
            if device.type == "mps":
                timing["mps_driver_allocated_bytes_after_prediction"] = torch.mps.driver_allocated_memory()
            timings.append(timing)
            print(f"{input_mode} {views}view {sample['object_id']}: {elapsed:.2f}s", flush=True)
            for source in ("depth", "point"):
                for protocol in ("median", "known_distance"):
                    try:
                        r = score_sample(pred, sample, protocol, source, oracle_intrinsics)
                    except ValueError as e:
                        r = {"object_id": sample["object_id"], "views": views, "source": source, "protocol": protocol, "error": str(e)}
                    records.append(r)
            if outdir:
                # Store all first-view outputs so any worst result can be inspected later.
                dest = Path(outdir) / "outputs" / f"{sample['object_id']}_{views}view.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, sketch=original_sketch, input_image=sample["images"][0].numpy(), reference_depth=sample["reference_depth"][0].numpy(),
                                    mask=sample["point_masks"][0].numpy(), predicted_depth=pred["depth"][0, ..., 0],
                                    predicted_points=pred["world_points"][0])
                snapshots.append(str(dest))
                (Path(outdir) / "progress.json").write_text(json.dumps({"input_mode": input_mode, "records": records, "timings": timings}, allow_nan=False))
    aggregate = summarize(records)
    worst = {}
    for key in aggregate:
        source, protocol, view = key.split("/")
        group = [r for r in records if r["source"] == source and r["protocol"] == protocol and f"{r['views']}view" == view]
        metric = "absrel" if source == "depth" else "point_l2_render_units"
        worst[key] = sorted(group, key=lambda r: float("inf") if "error" in r else r[metric], reverse=True)[:k]
    report = {"dataset": info, "asset_hashes": hashes, "split": split, "size": size,
              "input_mode": input_mode, "device": str(device), "timings": timings,
              "reference_baselines": baselines,
              "oracle_intrinsics": oracle_intrinsics, "summary": aggregate, "records": records, "worst": worst,
              "scale_note": "Oracle median alignment or one known GT distance; neither measures zero-shot metric scale. Anchors excluded from known-distance scoring."}
    if outdir:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
