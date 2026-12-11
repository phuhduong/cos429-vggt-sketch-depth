"""Before/after post-training comparison for the backbone baselines.

Before = the model at step 0 (configured backbone weights + randomly initialised decoder, training seed).
After  = best.pt of the training run (selected on the 20 validation objects).
Inputs are G-Objaverse renders converted to sketches by the Informative Drawings generator; OpenSketch
is real human drawings (landmark depth ordering).
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["vgg16_pretrained", "vgg16_random", "resnet50_pretrained", "dinov2_vits14_frozen"]
PRETTY = {"vgg16_pretrained": "VGG-16 (ImageNet init)", "vgg16_random": "VGG-16 (random init)",
          "resnet50_pretrained": "ResNet-50 (ImageNet init)", "dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen) + decoder"}
load = lambda p: json.loads(Path(p).read_text())


def scores(run):
    out = {}
    ev = Path(run) / "eval" / "results.json"
    if ev.exists():
        r = load(ev); g = [v for k, v in r["groups"].items() if not k.startswith("flat/")][0]
        out.update(order=100 * g["ordering_accuracy"]["mean"], absrel=100 * g["absrel"]["mean"], normal=g["normal_mean_deg"]["mean"],
                   flat_absrel=100 * r["groups"]["flat/flat/0view"]["absrel"]["mean"], n=r["objects"])
    os_ = Path(run) / "opensketch" / "results.json"
    if os_.exists():
        out["opensketch"] = 100 * load(os_)["groups"]["depth/1view"]["object_macro_accuracy"]
    return out


def trained_run(runs_root, label):
    runs = [r for r in sorted(Path(runs_root).glob(f"*_{label}")) if (r / "run.json").exists() and not load(r / "run.json")["config"].get("overfit")]
    if not runs:
        raise SystemExit(f"no trained run for {label} in {runs_root}")
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/backbones"); ap.add_argument("--init", default="runs/backbones-init")
    ap.add_argument("--out", default="output/backbones")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for label in LABELS:
        before = scores(Path(a.init) / label); run = trained_run(a.runs, label); after = scores(run)
        meta = load(run / "run.json")
        val0 = Path(a.init) / label / "eval-validation" / "results.json"
        curve = []
        if val0.exists():
            r = load(val0); g = [v for k, v in r["groups"].items() if not k.startswith("flat/")][0]
            curve.append((0, 100 * g["ordering_accuracy"]["mean"], 100 * g["absrel"]["mean"]))
        for line in (run / "metrics.jsonl").read_text().splitlines():
            e = json.loads(line)
            if "val/ordering_accuracy" in e:
                curve.append((e["epoch"] + 1, 100 * e["val/ordering_accuracy"], 100 * e["val/absrel"]))
        curves[label] = curve
        rows.append(dict(label=label, before=before, after=after, steps=meta.get("steps_completed"), params=meta["parameter_counts"]["trainable"]))

    def cell(b, k, aft, fmt="{:.1f}"):
        bv, av = b.get(k), aft.get(k)
        if bv is None or av is None:
            return "n/a"
        return f"{fmt.format(bv)} → {fmt.format(av)} ({av - bv:+.1f})"

    md = ["# Backbone depth-from-sketch: accuracy before vs after post-training", "",
          "Inputs: G-Objaverse renders converted to line drawings by the Informative Drawings generator "
          "(contour_style, 512 px). **Before** = step 0: the backbone at its configured initialisation plus the "
          "randomly initialised depth decoder (same seed as training). **After** = `best.pt` after 10 epochs "
          f"({rows[0]['steps']} optimizer steps), checkpoint chosen on the 20 validation objects. Test = 210 held-out objects, "
          "view 00000. OpenSketch = 105 real human drawings of 12 designs, landmark depth ordering (design-macro accuracy).", "",
          "Chance level for depth-order accuracy is 50%; the flat GT-median plane scores 0% ordering (all ties) and "
          f"{rows[0]['after'].get('flat_absrel', float('nan')):.2f}% AbsRel.", "",
          "| Model | Trainable params | G-Objaverse sketch order acc (%) before → after | AbsRel (%) before → after (lower better) | Normal err (deg) before → after | OpenSketch order acc (%) before → after |",
          "|---|---:|---|---|---|---|"]
    for r in rows:
        md.append(f"| {PRETTY[r['label']]} | {r['params']:,} | {cell(r['before'], 'order', r['after'])} | {cell(r['before'], 'absrel', r['after'], '{:.2f}')} | "
                  f"{cell(r['before'], 'normal', r['after'])} | {cell(r['before'], 'opensketch', r['after'])} |")
    md += ["", "## Validation depth-order accuracy (%) by epoch (20 validation objects; epoch 0 = untrained)", ""]
    epochs = sorted({e for c in curves.values() for e, _, _ in c})
    md.append("| Model | " + " | ".join(f"ep {e}" for e in epochs) + " |")
    md.append("|---|" + "---:|" * len(epochs))
    for label, c in curves.items():
        d = {e: o for e, o, _ in c}
        md.append(f"| {PRETTY[label]} | " + " | ".join(f"{d[e]:.1f}" if e in d else "" for e in epochs) + " |")
    (out / "before-after.md").write_text("\n".join(md) + "\n")
    (out / "before-after.json").write_text(json.dumps({"rows": rows, "validation_curves": curves}, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = [PRETTY[r["label"]].replace(" + decoder", "\n+ decoder").replace(" (", "\n(") for r in rows]
    for ax, key, title, better in zip(axes, ["order", "opensketch", "absrel"],
                                      ["G-Objaverse sketch depth-order accuracy (%)", "OpenSketch depth-order accuracy (%)", "G-Objaverse AbsRel (%)"],
                                      ["higher is better", "higher is better", "lower is better"]):
        b = [r["before"].get(key, 0) for r in rows]; af = [r["after"].get(key, 0) for r in rows]
        x = range(len(rows)); w = 0.38
        ax.bar([i - w / 2 for i in x], b, w, label="before training (step 0)", color="#bbbbbb")
        ax.bar([i + w / 2 for i in x], af, w, label="after post-training (best.pt)", color="#1f77b4")
        for i, (bv, av) in enumerate(zip(b, af)):
            ax.text(i - w / 2, bv, f"{bv:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + w / 2, av, f"{av:.1f}", ha="center", va="bottom", fontsize=8)
        if key != "absrel":
            ax.axhline(50, ls="--", c="k", lw=0.8); ax.text(len(rows) - 0.5, 50.5, "chance", fontsize=8, ha="right")
        else:
            fl = rows[0]["after"].get("flat_absrel")
            if fl: ax.axhline(fl, ls="--", c="k", lw=0.8); ax.text(len(rows) - 0.5, fl, "flat plane", fontsize=8, ha="right", va="bottom")
        ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=8); ax.set_title(f"{title}\n({better})", fontsize=10)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Depth from Informative-Drawings sketches of G-Objaverse: before vs after post-training")
    fig.tight_layout(); fig.savefig(out / "before-after.png", dpi=150)
    print((out / "before-after.md").read_text())


if __name__ == "__main__":
    main()
