"""Assemble every backbone-baseline result into one PDF (output/backbones/backbone-results.pdf)."""
import argparse, json
from datetime import date
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

load = lambda p: json.loads(Path(p).read_text())
PRETTY = {"vgg16_pretrained": "VGG-16 (ImageNet init)", "vgg16_random": "VGG-16 (random init)",
          "resnet50_pretrained": "ResNet-50 (ImageNet init)", "dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen) + decoder"}
ORDER = list(PRETTY)


def table(data, widths=None, size=8):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde3ea")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("FONTSIZE", (0, 0), (-1, -1), size), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("ALIGN", (1, 1), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f9")])]))
    return t


def fig(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="output/backbones"); a = ap.parse_args()
    out = Path(a.out); summary = {r["label"]: r for r in load(out / "summary.json")}
    ba = load(out / "before-after.json"); rows = {r["label"]: r for r in ba["rows"]}; curves = ba["validation_curves"]
    ss = getSampleStyleSheet(); body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#333333"))
    h1, h2 = ss["Heading1"], ss["Heading2"]
    doc = SimpleDocTemplate(str(out / "backbone-results.pdf"), pagesize=landscape(letter), leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.6 * inch, bottomMargin=0.6 * inch, title="Backbone depth-from-sketch baselines")
    W = landscape(letter)[0] - 1.2 * inch
    S = []
    S.append(Paragraph("Can conventional pretrained backbones learn depth from sketches?", ss["Title"]))
    S.append(Paragraph(f"Backbone comparison on Informative-Drawings sketches of G-Objaverse. COS429 project, {date.today().isoformat()}.", body))
    S.append(Spacer(1, 8))
    S.append(Paragraph("Setup", h2))
    steps = rows[ORDER[0]]["steps"]
    S.append(Paragraph(
        "<b>Data.</b> G-Objaverse renders (dataset version shape-adaptation-500-v1: 500 train / 20 validation / 210 test objects, object-disjoint) "
        "converted to line drawings with the pretrained Informative Drawings generator (contour_style, 512 px). Ground truth is the rendered "
        "depth, normalised per scene as in the existing pipeline. Real-drawing transfer is measured on OpenSketch (105 drawings of 12 designs, "
        "landmark depth ordering, design-macro accuracy). <b>Models.</b> Four backbones share one small convolutional depth decoder "
        "(1x1 conv to 256 channels, three bilinear-upsample + 3x3 conv stages, exp output, bilinear resize to 518 px). VGG-16 and ResNet-50 are "
        "trained end-to-end; the DINOv2 ViT-S/14 backbone is frozen and only its decoder is trained (documented asymmetry). The two VGG-16 runs "
        "are identical except for initialisation. <b>Training.</b> Masked L1 on normalised depth + 0.5 x multi-scale gradient L1, AdamW lr 1e-4, "
        f"weight decay 0.01, cosine schedule, batch 8, 10 epochs = {steps} optimizer steps (one view per object per epoch), seed 20261207, one "
        "config per model, no sweeps. Checkpoints are selected by median-aligned AbsRel on the 20 validation objects; test and OpenSketch never "
        "select. Runs were executed on an Apple-silicon GPU (MPS). <b>Metrics.</b> Depth-order accuracy on 20k fixed reference pixel pairs "
        "(chance 50%, ties count as wrong); AbsRel after reference-median scale alignment (oracle scale); mean angular error of depth-derived "
        "normals with reference intrinsics; a flat plane at the GT median depth is the trivial baseline.", body))
    S.append(Spacer(1, 10))

    S.append(Paragraph("1. Accuracy before vs after post-training", h2))
    S.append(Paragraph("<b>Before</b> = step 0: the backbone at its configured initialisation plus the randomly initialised decoder (training seed). "
                       "<b>After</b> = best.pt. Deltas in parentheses.", body))
    S.append(Spacer(1, 4))
    def cell(r, k, fmt="{:.1f}"):
        b, af = r["before"].get(k), r["after"].get(k)
        return f"{fmt.format(b)} -> {fmt.format(af)} ({af - b:+.1f})"
    data = [["Model", "Trainable params", "G-Objaverse sketch\norder acc (%)", "AbsRel (%)\nlower better", "Normal err (deg)\nlower better", "OpenSketch\norder acc (%)"]]
    for l in ORDER:
        r = rows[l]; data.append([PRETTY[l], f"{r['params']:,}", cell(r, "order"), cell(r, "absrel", "{:.2f}"), cell(r, "normal"), cell(r, "opensketch")])
    data.append(["Flat GT-median plane", "0", "0.0 (all ties)", f"{rows[ORDER[0]]['after']['flat_absrel']:.2f}", "--", "--"])
    S.append(table(data, [2.4 * inch, 1.1 * inch, 1.6 * inch, 1.5 * inch, 1.5 * inch, 1.6 * inch]))
    S.append(Spacer(1, 8))
    S.append(PageBreak())
    S.append(Paragraph("Before vs after post-training (figure)", h2))
    S.append(fig(out / "before-after.png", W))
    S.append(PageBreak())

    S.append(Paragraph("2. Final test results with uncertainty", h2))
    data = [["Model", "Backbone\ntrainable", "Trainable\nparams", "Train time\n(min, MPS)", "Val AbsRel\n(%)", "Order acc (%)\n[95% CI vs flat]", "AbsRel (%)", "Normal err\n(deg)", "OpenSketch acc (%)\n[design 95% CI]"]]
    for l in ORDER:
        s = summary[l]; ci = s.get("ordering_vs_flat_ci") or [float("nan")] * 2; oci = s.get("opensketch_design_bootstrap_95ci") or [float("nan")] * 2
        data.append([PRETTY[l], "no (frozen)" if s["frozen"] else "yes", f"{s['trainable_params']:,}", f"{s['wall_clock_seconds'] / 60:.1f}",
                     f"{100 * s['best_val_absrel']:.2f}", f"{100 * s['ordering_accuracy']:.1f}  [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]",
                     f"{100 * s['absrel']:.2f}", f"{s['normal_mean_deg']:.1f}", f"{100 * s['opensketch_accuracy']:.1f}  [{100 * oci[0]:.1f}, {100 * oci[1]:.1f}]"])
    s0 = summary[ORDER[0]]
    data.append(["Flat GT-median plane", "--", "0", "--", "--", f"{100 * s0['flat_ordering_accuracy']:.1f}", f"{100 * s0['flat_absrel']:.2f}", "--", "--"])
    S.append(table(data, [2.3 * inch, 0.8 * inch, 0.9 * inch, 0.8 * inch, 0.8 * inch, 1.5 * inch, 0.8 * inch, 0.8 * inch, 1.5 * inch]))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Ordering-accuracy CI: paired object bootstrap (2,000 draws, 210 objects) of model minus flat plane (flat = 0). "
                       "OpenSketch CI: design-level bootstrap over the 12 designs. The VGG pretrained run's wall-clock includes the ImageNet "
                       "weight download and GPU warm-up, so train times are indicative only.", small))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Paired bootstrap, model minus flat plane (95% CI), other metrics", h2))
    data = [["Model", "AbsRel", "MAE / visible diagonal", "Depth relief ratio", "Normal mean (deg)"]]
    for l in ORDER:
        p = load(Path(summary[l]["run"]) / "eval" / "results.json")["paired_vs_flat"]
        f = lambda k, m=1: f"{m * p[k]['model_minus_flat_mean']:+.3f}  [{m * p[k]['bootstrap_object_95ci'][0]:+.3f}, {m * p[k]['bootstrap_object_95ci'][1]:+.3f}]"
        data.append([PRETTY[l], f("absrel", 100), f("mae_over_visible_diagonal", 100), f("depth_relief_ratio"), f("normal_mean_deg")])
    S.append(table(data, [2.4 * inch, 1.9 * inch, 1.9 * inch, 1.9 * inch, 1.9 * inch]))
    S.append(Paragraph("AbsRel and MAE in percentage points; negative = better than the flat plane. Depth relief ratio: predicted / true depth range "
                       "(flat plane = 0, so the column is the model's own ratio; values above 1 mean exaggerated relief).", small))
    S.append(PageBreak())

    S.append(Paragraph("3. Learning curves", h2))
    S.append(fig(out / "learning-curves.png", W * 0.9))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Validation depth-order accuracy (%) by epoch, 20 validation objects; epoch 0 = untrained", h2))
    epochs = sorted({e for c in curves.values() for e, _, _ in c})
    data = [["Model"] + [f"ep {e}" for e in epochs]]
    for l in ORDER:
        d = {e: o for e, o, _ in curves[l]}; data.append([PRETTY[l]] + [f"{d[e]:.1f}" if e in d else "" for e in epochs])
    S.append(table(data, [2.4 * inch] + [0.62 * inch] * len(epochs)))
    S.append(Spacer(1, 4))
    data = [["Model (validation AbsRel %)"] + [f"ep {e}" for e in epochs]]
    for l in ORDER:
        d = {e: v for e, _, v in curves[l]}; data.append([PRETTY[l]] + [f"{d[e]:.2f}" if e in d else "" for e in epochs])
    S.append(table(data, [2.4 * inch] + [0.62 * inch] * len(epochs)))
    S.append(PageBreak())

    S.append(Paragraph("4. OpenSketch per-design accuracy (%) after training", h2))
    per = {l: load(Path(summary[l]["run"]) / "opensketch" / "results.json")["groups"]["depth/1view"]["object_means"] for l in ORDER}
    designs = sorted(per[ORDER[0]])
    data = [["Design"] + [PRETTY[l].replace(" + decoder", "") for l in ORDER]]
    for dname in designs:
        data.append([dname] + [f"{100 * per[l][dname]:.1f}" for l in ORDER])
    data.append(["Macro mean (12 designs)"] + [f"{100 * summary[l]['opensketch_accuracy']:.1f}" for l in ORDER])
    S.append(table(data, [1.8 * inch] + [1.7 * inch] * 4))
    S.append(Spacer(1, 10))
    S.append(Paragraph("Six test objects sampled with seed 429: sketch input, ground-truth depth, and each model's prediction after median alignment, "
                       "shared colour range per row.", body))
    S.append(PageBreak())
    S.append(Paragraph("5. Qualitative results", h2))
    S.append(fig(out / "qualitative-grid.png", 6.45 * inch))
    S.append(PageBreak())

    S.append(Paragraph("6. Findings", h2))
    for t in [
        "Before post-training every model is at chance (about 52% ordering on sketches, 45 to 51% on OpenSketch); pretrained features give no zero-shot depth ordering from sketches.",
        "All four models learn depth ordering from sketches within 630 updates. Pretraining shows up as faster and larger gains: VGG-16 ImageNet init reaches 63.7% vs 58.8% for the identical random-init run, and 61.7% vs 53.3% on real OpenSketch drawings.",
        "The frozen DINOv2 ViT-S/14 with only a 0.49M-parameter decoder is best on every metric (70.0% ordering, 5.80% AbsRel, 70.9% OpenSketch) and is the only model whose AbsRel improvement over the flat plane is clearly significant.",
        "ResNet-50 matches VGG on ordering but its AbsRel is no better than the flat plane and its relief is exaggerated; it transfers poorly to OpenSketch (53.2%).",
        "Normal error is about 38 degrees for every model, barely changed from the untrained decoder: none of the models recovers surface orientation.",
    ]:
        S.append(Paragraph("- " + t, body))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Limitations", h2))
    for t in [
        "One seed and one configuration per model; the 20-object validation set is noisy, so curves are reported alongside selected checkpoints.",
        "DINOv2's backbone is frozen while VGG and ResNet are trained end-to-end; parameter counts are reported, but the comparison is not controlled for trainable capacity.",
        "The 210 test objects were previously inspected in the team's VGGT experiments, so they are a development set, not a clean held-out set.",
        "Sketches are synthetic (Informative Drawings, contour style); OpenSketch labels are sparse landmark orderings from fitted cameras, not dense depth.",
        "Training budget is 630 steps because the existing loader draws one of the four views per object per epoch; all models were still improving slowly.",
    ]:
        S.append(Paragraph("- " + t, body))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Artifacts: runs/backbones/&lt;run&gt;/{run.json, metrics.jsonl, best.pt, eval/, opensketch/}; runs/backbones-init/&lt;model&gt;/ (step-0 scores); "
                       "output/backbones/{tables.md, before-after.md, summary.json, learning-curves.png, qualitative-grid.png, before-after.png}. "
                       "Docs: docs/backbone-baselines.md.", small))
    doc.build(S)
    print(out / "backbone-results.pdf")


if __name__ == "__main__":
    main()
