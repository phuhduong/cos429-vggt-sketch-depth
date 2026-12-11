"""Multi-POV results as one PDF (output/multiview/multiview-results.pdf)."""
import argparse, json
from datetime import date
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

load = lambda p: json.loads(Path(p).read_text())
PRETTY = {"vgg16_pretrained": "VGG-16 (ImageNet)", "vgg16_random": "VGG-16 (random)", "resnet50_pretrained": "ResNet-50 (ImageNet)",
          "dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen)", "mv_vgg16_pretrained": "VGG-16 (ImageNet) + view fusion",
          "mv_dinov2_vits14_frozen": "DINOv2 ViT-S/14 (frozen) + view fusion"}


def table(data, widths=None, size=7.5):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde3ea")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("FONTSIZE", (0, 0), (-1, -1), size), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f9")])]))
    return t


def fig(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="output/multiview"); a = ap.parse_args()
    out = Path(a.out); rows = load(out / "summary.json")
    ss = getSampleStyleSheet(); body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5); h2 = ss["Heading2"]
    doc = SimpleDocTemplate(str(out / "multiview-results.pdf"), pagesize=landscape(letter), leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                            topMargin=0.6 * inch, bottomMargin=0.6 * inch, title="Multi-POV sketch depth with conventional backbones")
    W = landscape(letter)[0] - 1.0 * inch; S = []
    S.append(Paragraph("Multi-POV sketch depth with conventional backbones", ss["Title"]))
    S.append(Paragraph(f"Same object, 1 / 2 / 4 Informative-Drawings sketches from different cameras. COS429 project, {date.today().isoformat()}. "
                       "Companion to backbone-results.pdf; no VGGT code is used.", body))
    S.append(Spacer(1, 6)); S.append(Paragraph("How multiple images are handled in each model", h2))
    for t in [
        "<b>Independent (all four single-view models).</b> The trained backbone + decoder is run on each sketch separately. Views never exchange information. "
        "This is the baseline a multi-view method has to beat; its cross-view agreement is measured after the fact.",
        "<b>Fused: VGG-16 (ImageNet) + view fusion.</b> Each sketch goes through the same VGG-16 trunk (conv1-conv5_3, trained end-to-end) giving a 512-channel "
        "stride-16 map. A 1x1 conv projects it to 256 channels; tokens get a fixed 2-D sin/cos position code plus a learned reference-view code on view 0 "
        "(other views get a second learned code). Two layers of alternating attention follow, as in VGGT: a <i>frame</i> block where tokens attend only within "
        "their own view, then a <i>global</i> block where tokens of all views of the object attend to each other (4 heads, width 256, 3.3 M params). "
        "Each view's fused token grid is reshaped to a map and decoded by the same small conv depth decoder as the single-view models, one depth map per view.",
        "<b>Fused: DINOv2 ViT-S/14 (frozen) + view fusion.</b> Identical fusion and decoder, but the per-view encoder is the frozen DINOv2 ViT-S/14 patch-token grid "
        "(384 channels, stride 14). Only projection, fusion and decoder are trained (3.7 M params). The backbone itself never sees other views; all cross-view "
        "reasoning happens in the two fusion layers.",
        "<b>Training.</b> Same data, loss, optimizer, lr and seed as the single-view runs. Each epoch interleaves 1-view batches (8 objects) and 2-view batches "
        "(4 objects, legal pairs from the dataset's reprojection checks), so every step sees 8 images. 6 epochs = 1,128 steps (single-view: 630 steps). "
        "Checkpoint selection: AbsRel of view 0 under 2-view input on the 20 validation objects. 4-view input is never seen in training.",
        "<b>Cameras are never model input.</b> Ground-truth cameras are used only by the consistency metric: each view's predicted depth is median-scaled, "
        "unprojected with the reference intrinsics, warped into another view and compared with the prediction there (median relative error and % of pixels "
        "within 2%). <i>Shared</i> = one scale fitted on view 0 for all views (tests a common predicted scale); <i>per-view</i> = each view aligned to its own GT "
        "(tests shape agreement only); <i>GT</i> = the same check on reference depths, the ceiling.",
    ]:
        S.append(Paragraph(t, body)); S.append(Spacer(1, 3))
    S.append(PageBreak())
    S.append(Paragraph("Results: 210 test objects, views in dataset order (00000, 00003, 00001, 00002)", h2))
    f1 = lambda x: "" if x is None else f"{x:.1f}"
    data = [["Model", "Mode", "Views", "Trainable\nparams", "Order acc\nview 0 (%)", "Order acc\nmean views (%)", "AbsRel\nview 0 (%)", "AbsRel\nmean (%)",
             "Consistency shared\nmed err % / within 2%", "Consistency per-view\nmed err % / within 2%", "GT ceiling\nmed err % / within 2%"]]
    for r in rows:
        cons = lambda e, f: f"{f1(r.get(e))} / {f1(r.get(f))}" if r.get(e) is not None else "--"
        data.append([PRETTY.get(r["label"], r["label"]), r["mode"], str(r["views"]), f"{r['params']:,}", f1(r["view0_order"]), f1(r["mean_order"]),
                     f"{r['view0_absrel']:.2f}", f"{r['mean_absrel']:.2f}", cons("cons_shared_err", "cons_shared_frac"), cons("cons_view_err", "cons_view_frac"), cons("gt_err", "gt_frac")])
    S.append(table(data, [1.9 * inch, 0.8 * inch, 0.45 * inch, 0.8 * inch, 0.75 * inch, 0.85 * inch, 0.65 * inch, 0.65 * inch, 1.1 * inch, 1.1 * inch, 1.0 * inch]))
    S.append(Spacer(1, 4))
    S.append(Paragraph("View-0 columns are directly comparable with the single-view tables in backbone-results.pdf (same view, same protocol). "
                       "Chance ordering accuracy is 50%; the flat plane scores 0% ordering and 6.62% AbsRel. Mean-over-views columns include views 00003/00001/00002, "
                       "which are different camera positions and may be easier or harder than view 00000.", small))
    S.append(PageBreak())
    S.append(Paragraph("Figure", h2)); S.append(fig(out / "multiview.png", W))
    S.append(PageBreak())
    S.append(Paragraph("Findings", h2))
    for t in load(out / "findings.json") if (out / "findings.json").exists() else ["(findings.json not written)"]:
        S.append(Paragraph("- " + t, body))
    S.append(Spacer(1, 6)); S.append(Paragraph("Limitations", h2))
    for t in ["One configuration and one seed for the fusion; the fused models train for 1,128 steps vs 630 for the single-view models and carry 3.3 M extra parameters.",
              "Consistency is measured with ground-truth cameras and oracle median scale, so it is a diagnostic of agreement between predictions, not metric multi-view reconstruction.",
              "OpenSketch is single-drawing by construction and is not part of this evaluation.",
              "Synthetic sketches, 210 development test objects previously inspected in the team's VGGT experiments."]:
        S.append(Paragraph("- " + t, body))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Artifacts: runs/backbones/&lt;run&gt;/eval-mv{2,4}/, runs/multiview/&lt;run&gt;/{run.json, metrics.jsonl, best.pt, eval-mv{1,2,4}/}, "
                       "output/multiview/{tables.md, summary.json, multiview.png}. Docs: docs/multiview-baselines.md.", small))
    doc.build(S); print(out / "multiview-results.pdf")


if __name__ == "__main__":
    main()
