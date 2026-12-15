"""Multi-POV report: independent single-view models vs fused multi-view models at 1, 2 and 4 views."""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

load = lambda p: json.loads(Path(p).read_text())
PRETTY = {"vgg16_pretrained": "VGG-16 (ImageNet)", "vgg16_random": "VGG-16 (random)", "resnet50_pretrained": "ResNet-50 (ImageNet)",
          "dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen)", "mv_vgg16_pretrained": "VGG-16 (ImageNet) + view fusion",
          "mv_dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen) + view fusion"}


def runs_with(root, pattern="*/run.json"):
    out = []
    for rj in sorted(Path(root).glob(pattern)):
        meta = load(rj)
        if meta.get("config", {}).get("overfit") or meta.get("status") != "complete":
            continue
        out.append((rj.parent, meta))
    return out


def collect(runs_root, multiview_root):
    rows = []
    for run, meta in runs_with(runs_root) + runs_with(multiview_root):
        mode = "fused" if meta.get("multiview") else "independent"
        if mode == "independent":
            ev = run / "eval" / "results.json"
            if ev.exists():
                r = load(ev); g = [v for k, v in r["groups"].items() if not k.startswith("flat/")][0]
                rows.append(dict(label=meta["label"], mode=mode, views=1, run=str(run), params=meta["parameter_counts"]["trainable"],
                                 view0_order=100 * g["ordering_accuracy"]["mean"], mean_order=100 * g["ordering_accuracy"]["mean"],
                                 view0_absrel=100 * g["absrel"]["mean"], mean_absrel=100 * g["absrel"]["mean"], n=r["objects"]))
        for v in (1, 2, 4):
            ev = run / f"eval-mv{v}" / "results.json"
            if not ev.exists():
                continue
            r = load(ev); s = r["summary"]
            row = dict(label=meta["label"], mode=mode, views=v, run=str(run), params=meta["parameter_counts"]["trainable"], n=r["objects"],
                       view0_order=100 * s["view0_ordering_accuracy"]["mean"], mean_order=100 * s["mean_ordering_accuracy"]["mean"],
                       view0_absrel=100 * s["view0_absrel"]["mean"], mean_absrel=100 * s["mean_absrel"]["mean"],
                       view0_order_ci=[100 * x for x in s["view0_ordering_accuracy"].get("bootstrap_object_95ci", [])],
                       mean_order_ci=[100 * x for x in s["mean_ordering_accuracy"].get("bootstrap_object_95ci", [])])
            if v > 1:
                row.update(cons_shared_err=100 * s["consistency_shared_scale/median_relative_depth_error"]["mean"],
                           cons_shared_frac=100 * s["consistency_shared_scale/fraction_within_2pct"]["mean"],
                           cons_view_err=100 * s["consistency_per_view_scale/median_relative_depth_error"]["mean"],
                           cons_view_frac=100 * s["consistency_per_view_scale/fraction_within_2pct"]["mean"],
                           gt_err=100 * s["gt_consistency/median_relative_depth_error"]["mean"], gt_frac=100 * s["gt_consistency/fraction_within_2pct"]["mean"])
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/backbones"); ap.add_argument("--multiview", default="runs/multiview"); ap.add_argument("--out", default="output/multiview")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = collect(a.runs, a.multiview)
    order = list(PRETTY)
    rows.sort(key=lambda r: (order.index(r["label"]) if r["label"] in order else 99, r["views"]))
    f1 = lambda x: "" if x is None else f"{x:.1f}"
    datasets = sorted({Path(r["run"]).joinpath("run.json").exists() and load(Path(r["run"]) / "run.json")["dataset"].get("name", "") for r in rows} - {False, ""})
    style = "design sketches (drawing cache)" if any("design-sketch" in d for d in datasets) else "Informative-Drawings sketches"
    md = ["# Multi-POV depth from sketches: independent vs fused views", "",
          f"Training data: {', '.join(datasets)}. Inputs: 1, 2 or 4 {style} of the same G-Objaverse test object (210 objects; views in dataset order 00000, 00003, 00001, 00002). "
          "**independent** = the trained single-view model run on each view separately. **fused** = MultiViewDepthNet: shared backbone per view, "
          "two layers of alternating frame (within-view) / global (across-view) self-attention over the backbone's patch tokens, shared conv decoder. "
          "View-0 metrics are directly comparable with the single-view tables. Consistency: predicted depth of view a warped into view b with the GT cameras "
          "and compared with the prediction there (median relative error, % of pixels within 2%); *shared* uses one scale fitted on view 0 for all views, "
          "*per-view* aligns each view to its own GT first; *GT* is the same check on the reference depths (ceiling).", "",
          "| Model | Mode | Views | Trainable params | Order acc view 0 (%) | Order acc mean over views (%) | AbsRel view 0 (%) | AbsRel mean (%) | Consistency shared: med err % / within 2% | Consistency per-view: med err % / within 2% | GT: med err % / within 2% |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        cons = lambda e, f: f"{f1(r.get(e))} / {f1(r.get(f))}" if r.get(e) is not None else "--"
        md.append(f"| {PRETTY.get(r['label'], r['label'])} | {r['mode']} | {r['views']} | {r['params']:,} | {f1(r['view0_order'])} | {f1(r['mean_order'])} | "
                  f"{r['view0_absrel']:.2f} | {r['mean_absrel']:.2f} | {cons('cons_shared_err', 'cons_shared_frac')} | {cons('cons_view_err', 'cons_view_frac')} | {cons('gt_err', 'gt_frac')} |")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(rows, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    labels = [l for l in order if any(r["label"] == l for r in rows)]
    for ax, key, title in zip(axes[:2], ["view0_order", "mean_order"], ["Depth-order accuracy, view 0 (%)", "Depth-order accuracy, mean over input views (%)"]):
        for l in labels:
            pts = sorted((r["views"], r[key]) for r in rows if r["label"] == l)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ls="-" if l.startswith("mv_") else "--", label=PRETTY[l])
        ax.set_xticks([1, 2, 4]); ax.set_xlabel("sketch views given to the model"); ax.set_title(title, fontsize=10); ax.axhline(50, c="k", lw=0.6, ls=":")
    axes[0].legend(fontsize=7)
    ax = axes[2]
    mv = [r for r in rows if r["views"] in (2, 4) and r.get("cons_shared_frac") is not None]
    short = {"vgg16_pretrained": "VGG\nIN", "vgg16_random": "VGG\nrand", "resnet50_pretrained": "RN50", "dinov2_vits14_frozen": "DINO",
             "mv_vgg16_pretrained": "VGG\n+fus", "mv_dinov2_vits14_frozen": "DINO\n+fus"}
    names = [f"{short.get(r['label'], r['label'])}\n{r['views']}v" for r in mv]
    x = range(len(mv)); w = 0.4
    ax.bar([i - w / 2 for i in x], [r["cons_shared_frac"] for r in mv], w, label="shared scale", color="#1f77b4")
    ax.bar([i + w / 2 for i in x], [r["cons_view_frac"] for r in mv], w, label="per-view scale", color="#9ecae1")
    if mv:
        ax.axhline(mv[0]["gt_frac"], c="k", ls="--", lw=0.8); ax.text(0, mv[0]["gt_frac"] + 1, "GT depth ceiling", fontsize=7)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=6.5); ax.set_title("Cross-view consistency: % reprojected pixels within 2% (higher better)", fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("Multi-POV sketches of one object: independent single-view models (dashed) vs fused multi-view models (solid)")
    fig.tight_layout(); fig.savefig(out / "multiview.png", dpi=150)
    print((out / "tables.md").read_text())


if __name__ == "__main__":
    main()
