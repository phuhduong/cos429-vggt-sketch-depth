"""Tables, learning curves and side-by-side grids for the backbone comparison. No GPU work."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load(p):
    return json.loads(Path(p).read_text())


def collect(runs_root):
    rows = []
    for run in sorted(Path(runs_root).glob("*/")):
        if not (run / "run.json").exists():
            continue
        meta = load(run / "run.json")
        if meta["config"].get("overfit"):
            continue
        item = {"run": str(run), "label": meta["label"], "status": meta["status"], "backbone": meta["config"]["backbone"],
                "init": meta["config"]["init"], "frozen": meta["config"]["freeze_backbone"], "input_mode": meta["config"]["input_mode"],
                "trainable_params": meta["parameter_counts"]["trainable"], "total_params": meta["parameter_counts"]["total"],
                "wall_clock_seconds": meta.get("wall_clock_seconds"), "steps": meta.get("steps_completed"),
                "best_val_absrel": meta.get("best_selection_score")}
        ev = run / "eval" / "results.json"
        if ev.exists():
            r = load(ev); key = f"{r['conventions']['input'].split()[0]}/{r['label']}/1view"
            g = r["groups"].get(key, {})
            item.update(eval_complete=r["complete"], eval_objects=r["objects"], eval_failures=r["failures"],
                        ordering_accuracy=g.get("ordering_accuracy", {}).get("mean"), absrel=g.get("absrel", {}).get("mean"),
                        normal_mean_deg=g.get("normal_mean_deg", {}).get("mean"),
                        ordering_vs_flat_ci=r["paired_vs_flat"].get("ordering_accuracy", {}).get("bootstrap_object_95ci"))
            flat = r["groups"].get("flat/flat/0view", {})
            item["flat_ordering_accuracy"] = flat.get("ordering_accuracy", {}).get("mean"); item["flat_absrel"] = flat.get("absrel", {}).get("mean")
        os_ = run / "opensketch" / "results.json"
        if os_.exists():
            h = load(os_); g = h["groups"].get("depth/1view", {})
            item.update(opensketch_complete=h["complete"], opensketch_accuracy=g.get("object_macro_accuracy"), opensketch_objects=g.get("objects"))
            means = g.get("object_means", {})
            if means:
                a = np.array(list(means.values())); ix = np.random.default_rng(42).integers(len(a), size=(10000, len(a)))
                item["opensketch_design_bootstrap_95ci"] = np.quantile(a[ix].mean(1), [.025, .975]).tolist()
        rows.append(item)
    return rows


def tables(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    fields = ["label", "backbone", "init", "frozen", "input_mode", "trainable_params", "wall_clock_seconds", "steps", "best_val_absrel",
              "ordering_accuracy", "absrel", "normal_mean_deg", "flat_ordering_accuracy", "opensketch_accuracy", "eval_complete", "opensketch_complete"]
    with (out / "tables.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    def fmt(v, pct=False, nd=2):
        if v is None: return "--"
        return f"{100*v:.{nd}f}" if pct else (f"{v:,}" if isinstance(v, int) else f"{v:.{nd}f}")
    lines = ["| Model | Backbone trainable | Trainable params | Train time (min) | Val AbsRel | Order acc (%) | AbsRel (%) | Normal err (deg) | OpenSketch order acc (%) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['label']} | {'no (frozen)' if r['frozen'] else 'yes'} | {fmt(r['trainable_params'])} | "
                     f"{fmt((r['wall_clock_seconds'] or 0)/60)} | {fmt(r['best_val_absrel'],True)} | {fmt(r.get('ordering_accuracy'),True)} | "
                     f"{fmt(r.get('absrel'),True)} | {fmt(r.get('normal_mean_deg'))} | {fmt(r.get('opensketch_accuracy'),True)} |")
    flat = next((r for r in rows if r.get("flat_ordering_accuracy") is not None), None)
    if flat:
        lines.append(f"| flat GT-median plane (baseline) | -- | 0 | -- | -- | {fmt(flat['flat_ordering_accuracy'],True)} | {fmt(flat['flat_absrel'],True)} | -- | -- |")
    notes = ["", "Conventions: single Informative-Drawings sketch (view 00000) at 518 px; ordering accuracy on 20k fixed reference pairs; "
             "AbsRel after reference-median scale alignment (oracle scale); normals derived from depth with reference intrinsics. "
             "OpenSketch: landmark depth ordering, drawings averaged within design then 12 designs equally; sparse fitted-camera labels. "
             "DINOv2 backbone frozen (decoder only); VGG/ResNet trained end-to-end. 210 development test objects; validation selects checkpoints."]
    (out / "tables.md").write_text("\n".join(lines + notes) + "\n")
    print("\n".join(lines))


def curves(rows, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for r in rows:
        ev = [json.loads(l) for l in (Path(r["run"]) / "metrics.jsonl").read_text().splitlines()]
        steps = [e["step"] for e in ev if "train/loss" in e]; loss = [e["train/loss"] for e in ev if "train/loss" in e]
        if steps:
            k = max(1, len(loss) // 200); sm = np.convolve(loss, np.ones(k) / k, mode="valid")
            axs[0].plot(steps[k - 1:], sm, label=r["label"])
        ep = [e for e in ev if "val/absrel" in e]
        if ep:
            axs[1].plot([e["step"] for e in ep], [e["val/absrel"] for e in ep], marker="o", label=r["label"])
    axs[0].set(title="Training loss (smoothed)", xlabel="optimizer step", ylabel="L1 + 0.5 grad"); axs[0].set_yscale("log"); axs[0].legend(fontsize=8)
    axs[1].set(title="Validation AbsRel (20 objects, median-aligned)", xlabel="optimizer step", ylabel="AbsRel"); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "learning-curves.png", dpi=160); plt.close(fig)


def grid(rows, out, n=6, seed=429):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = [r for r in rows if (Path(r["run"]) / "eval" / "outputs").exists()]
    if not rows:
        return
    ids = sorted(p.stem for p in (Path(rows[0]["run"]) / "eval" / "outputs").glob("*.npz"))
    for r in rows[1:]:
        ids = [i for i in ids if (Path(r["run"]) / "eval" / "outputs" / f"{i}.npz").exists()]
    chosen = list(np.random.default_rng(seed).choice(ids, min(n, len(ids)), replace=False))  # reproducible, not hand-picked
    cols = 2 + len(rows)
    fig, axs = plt.subplots(len(chosen), cols, figsize=(2.2 * cols, 2.2 * len(chosen)))
    axs = np.atleast_2d(axs)
    for i, oid in enumerate(chosen):
        ref = None
        for j, r in enumerate(rows):
            with np.load(Path(r["run"]) / "eval" / "outputs" / f"{oid}.npz") as z:
                if ref is None:
                    ref = z["reference_depth"]; mask = z["mask"]; img = z["input_image"].transpose(1, 2, 0)
                    vmin, vmax = np.percentile(ref[mask], [2, 98])
                    axs[i, 0].imshow(img); axs[i, 0].set_title("sketch" if i == 0 else ""); axs[i, 1].imshow(np.where(mask, ref, np.nan), cmap="viridis_r", vmin=vmin, vmax=vmax); axs[i, 1].set_title("GT depth" if i == 0 else "")
                d = z["predicted_depth"]; d = d * np.median(ref[mask]) / np.median(d[mask])  # same median alignment as the metrics
                axs[i, 2 + j].imshow(np.where(mask, d, np.nan), cmap="viridis_r", vmin=vmin, vmax=vmax); axs[i, 2 + j].set_title(r["label"] if i == 0 else "", fontsize=8)
        axs[i, 0].set_ylabel(oid[:8], fontsize=7)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Objects sampled with seed {seed}; predictions median-aligned to GT; shared colour range per row", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "qualitative-grid.png", dpi=150); plt.close(fig)
    (out / "qualitative-grid-objects.json").write_text(json.dumps({"seed": seed, "objects": chosen}, indent=2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs/backbones"); ap.add_argument("--out", default="output/backbones"); a = ap.parse_args()
    rows = collect(a.runs); out = Path(a.out); tables(rows, out)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    curves(rows, out); grid(rows, out); print("wrote", out)


if __name__ == "__main__":
    main()
