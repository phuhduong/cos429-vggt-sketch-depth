# AI-generated analysis of saved predictions; no model inference or training.
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import score_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark")
    args = parser.parse_args()
    root = Path(args.benchmark)
    reports = {mode: json.loads((root / mode / "report.json").read_text()) for mode in ("sketch", "rgb")}
    dataset = SketchDataset("data", "data/datasets/pilot20-overfit-v1", "train", size=518, views=1)
    samples = {s["object_id"]: s for s in dataset}
    analysis = {"protocol": "20 objects, equal object weighting, A scored for A and A+B, float32 MPS, 518px",
                "constant_depth_absrel": float(np.mean([r["constant_median_depth_absrel"] for r in reports["sketch"]["reference_baselines"]])),
                "groups": {}, "oracle_intrinsics_diagnostic": {}}
    for mode, report in reports.items():
        for views in (1, 2):
            times = [t["seconds"] for t in report["timings"] if t["views"] == views]
            memories = [t["mps_driver_allocated_bytes_after_prediction"] for t in report["timings"] if t["views"] == views]
            for head in ("depth", "point"):
                for protocol in ("median", "known_distance"):
                    group = [r for r in report["records"] if r["views"] == views and r["source"] == head and r["protocol"] == protocol]
                    key = f"{mode}/{head}/{protocol}/{views}view"
                    good = [r for r in group if "error" not in r]
                    analysis["groups"][key] = {"objects": len(group), "failures": len(group)-len(good),
                        "mean_absrel": float(np.mean([r["absrel"] for r in good])) if len(good)==len(group) else None,
                        "median_object_absrel": float(np.median([r["absrel"] for r in good])) if len(good)==len(group) else None,
                        "mean_inference_seconds": float(np.mean(times)), "median_inference_seconds": float(np.median(times)),
                        "max_observed_driver_memory_GiB": float(max(memories)/2**30)}
            oracle = []
            for oid, sample in samples.items():
                with np.load(root / mode / "outputs" / f"{oid}_{views}view.npz") as saved:
                    pred = {"depth": saved["predicted_depth"][None, ..., None]}
                result = score_sample(pred, sample, "known_distance", "depth", oracle_intrinsics=True)
                result["views"] = views
                oracle.append(result)
            analysis["oracle_intrinsics_diagnostic"][f"{mode}/{views}view"] = {
                "mean_absrel": float(np.mean([r["absrel"] for r in oracle])),
                "median_object_absrel": float(np.median([r["absrel"] for r in oracle])), "records": oracle}
    (root / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, head in zip(axes, ("depth", "point")):
        positions = np.arange(4)
        conditions = [("rgb", 1), ("rgb", 2), ("sketch", 1), ("sketch", 2)]
        vals = [analysis["groups"][f"{mode}/{head}/median/{views}view"]["mean_absrel"] * 100 for mode, views in conditions]
        ax.bar(positions, vals, color=["#899396", "#899396", "#236a72", "#236a72"], width=.65)
        medians = [analysis["groups"][f"{mode}/{head}/median/{views}view"]["median_object_absrel"]*100 for mode,views in conditions]
        ax.scatter(positions, medians, s=35, marker="D", color="black", label="Median object", zorder=3)
        for i, value in enumerate(vals):
            ax.text(i, value+.2, f"{value:.2f}%", ha="center", weight="bold")
        ax.axhline(analysis["constant_depth_absrel"] * 100, color="#a05a34", linestyle="--", label="Oracle constant depth")
        ax.set_xticks(positions, ["RGB\n1 view", "RGB\n2 views", "Sketch\n1 view", "Sketch\n2 views"])
        ax.set_ylabel("Median-aligned absolute relative depth error (%)")
        ax.set_xlabel("Input condition; same 20 reference views scored")
        ax.set_title("Depth head" if head=="depth" else "Point head: first-camera Z")
        ax.set_ylim(0, max(max(vals),analysis["constant_depth_absrel"]*100)*1.4)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Pretrained VGGT on the synthetic pilot · lower error is better", fontsize=13)
    fig.text(.5, -.13, "Source: local MPS benchmark, 6 December 2026. Bars: equal-object means; diamonds: median objects. No fine-tuning.\nTwo-sketch depth improves on 17/20 objects; one 94.6% error raises its mean above single-view performance.", ha="center", fontsize=9)
    fig.savefig(root / "depth-performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    def find(mode, head, views, oid):
        return next(r for r in reports[mode]["records"] if r["object_id"]==oid and r["source"]==head and r["protocol"]=="median" and r["views"]==views)

    ids = sorted(samples, key=lambda oid: find("sketch", "depth", 1, oid)["absrel"] - find("rgb", "depth", 1, oid)["absrel"], reverse=True)[:3]
    fig, axes = plt.subplots(3, 6, figsize=(15, 8), constrained_layout=True)
    for row, oid in enumerate(ids):
        sample = samples[oid]
        mask = sample["point_masks"][0].numpy()
        target = sample["reference_depth"][0].numpy()
        # Zoom to the foreground to make thin objects legible; same crop across all panels.
        yy, xx = np.where(mask)
        y0,y1=max(0,yy.min()-15),min(518,yy.max()+16)
        x0,x1=max(0,xx.min()-15),min(518,xx.max()+16)
        crop=np.s_[y0:y1,x0:x1]
        axes[row,0].imshow(sample["rgb"][0][crop]); axes[row,0].set_title("Rendered RGB" if row==0 else oid[:12])
        axes[row,1].imshow(sample["images"][0].numpy().transpose(1,2,0)[crop]); axes[row,1].set_title("Input sketch")
        lo,hi=np.percentile(target[mask],[1,99])
        depth_maps = [("Reference depth", target)]
        for mode, head, views, label in [("rgb","depth",1,"RGB / depth head / 1 view"), ("sketch","depth",1,"Sketch / depth head / 1 view"), ("sketch","point",2,"Sketch / point head / 2 views")]:
            with np.load(root / mode / "outputs" / f"{oid}_{views}view.npz") as saved:
                depth = saved["predicted_depth"] if head=="depth" else saved["predicted_points"][...,2]
            score=find(mode,head,views,oid)
            depth_maps.append((f"{label}\nAbsRel {score['absrel']*100:.1f}%",depth*score["depth_scale"]))
        for col,(label,depth) in enumerate(depth_maps,start=2):
            image=axes[row,col].imshow(np.ma.masked_where(~mask,depth)[crop],vmin=lo,vmax=hi,cmap="viridis")
            axes[row,col].set_title(label,fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
        bar=fig.colorbar(image,ax=axes[row,2:].tolist(),shrink=.7,pad=.01)
        bar.set_label("Camera Z (render units)")
    fig.suptitle("Three largest single-view sketch–RGB error gaps · oracle median scale alignment",fontsize=13)
    fig.text(.5,-.025,"Shared depth color scale within each row (reference 1st–99th percentile); foreground only. Crops match across each row. These are selected failures, not average examples.",ha="center",fontsize=9)
    fig.savefig(root / "selected-failures.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"groups":analysis["groups"],"oracle_intrinsics":{k:{a:b for a,b in v.items() if a!='records'} for k,v in analysis['oracle_intrinsics_diagnostic'].items()}},indent=2))


if __name__ == "__main__":
    main()
