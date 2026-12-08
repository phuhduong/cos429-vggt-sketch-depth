# AI-generated experiment-record generator. Not a student-authored course submission.
"""Use project Python for `assets`, bundled PDF Python for `pdf`."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/mps-baseline-20261206T215716Z"
ASSETS = ROOT / "tmp/pdfs"
OUTPUT = ROOT / "output/pdf/vggt-mps-benchmark-report.pdf"
IDS = ["06eb4f05ac214a8d8711320aae5eb3b7", "1e3b73f9365e42c587048d7402027d14", "af0408345a48478096df0e638352fc9c"]


def read(name):
    return json.loads((RUN / name).read_text())


def assets():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sketch_depth.data import SketchDataset
    reports = {m: read(f"{m}/report.json") for m in ("rgb", "sketch")}
    samples = {s["object_id"]: s for s in SketchDataset(ROOT / "data", ROOT / "data/datasets/pilot20-overfit-v1", "train", size=518, views=1) if s["object_id"] in IDS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    def score(oid, mode, head, views):
        return next(r for r in reports[mode]["records"] if r["object_id"]==oid and r["source"]==head and r["views"]==views and r["protocol"]=="median")

    def render_row(fig, axes, oid, detailed=False):
        sample = samples[oid]
        mask = sample["point_masks"][0].numpy()
        target = sample["reference_depth"][0].numpy()
        y,x = np.where(mask)
        crop = np.s_[max(0,y.min()-12):min(518,y.max()+13), max(0,x.min()-12):min(518,x.max()+13)]
        lo,hi = np.percentile(target[mask], [1,99])
        items = [("Rendered RGB", sample["rgb"][0], False),
                 ("Input sketch", sample["images"][0].numpy().transpose(1,2,0), False),
                 ("Reference depth", target, True)]
        cases = [("rgb","depth",1,"RGB: depth / 1 view"), ("sketch","depth",1,"Sketch: depth / 1 view"),
                 ("sketch","depth",2,"Sketch: depth / 2 views"), ("sketch","point",2,"Sketch: point Z / 2 views")] if detailed else [("sketch","depth",1,"Sketch: depth / 1 view")]
        for mode,head,views,label in cases:
            with np.load(RUN / mode / "outputs" / f"{oid}_{views}view.npz") as saved:
                depth = saved["predicted_depth"] if head=="depth" else saved["predicted_points"][...,2]
            metric=score(oid,mode,head,views)
            items.append((f"{label}\nAbsRel {100*metric['absrel']:.1f}%", depth*metric["depth_scale"], True))
        image=None
        for ax,(title,value,is_depth) in zip(axes,items):
            ax.set_title(title,fontsize=8.3,pad=6)
            if is_depth:
                image=ax.imshow(np.ma.masked_where(~mask,value)[crop],vmin=lo,vmax=hi,cmap="viridis")
            else:
                ax.imshow(value[crop])
            ax.axis("off")
        if detailed:
            axes[-1].axis("off")
            color_ax=axes[-1].inset_axes([.15,.12,.16,.67])
            cb=fig.colorbar(image,cax=color_ax)
            cb.ax.tick_params(labelsize=8)
            cb.set_label("Camera Z\n(render units)",fontsize=8)
        else:
            cb=fig.colorbar(image,ax=axes.tolist(),fraction=.025,pad=.02,shrink=.75)
            cb.ax.tick_params(labelsize=8)
            cb.set_label("Render units",fontsize=8)

    fig, ax=plt.subplots(2,4,figsize=(7.25,4.5),layout="constrained")
    render_row(fig,ax.ravel(),IDS[0],True)
    fig.savefig(ASSETS / "failure-severe.png",dpi=220)
    plt.close(fig)
    fig,ax=plt.subplots(2,4,figsize=(7.25,4.8),layout="constrained")
    for row,oid in enumerate(IDS[1:]):
        render_row(fig,ax[row],oid)
    fig.savefig(ASSETS / "failure-structure.png",dpi=220)
    plt.close(fig)


def pdf():
    from reportlab.pdfgen import canvas
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from PIL import Image as PILImage
    a=read("analysis.json")
    bench=read("benchmark.json")
    reports={m:read(f"{m}/report.json") for m in ("rgb","sketch")}
    version=json.loads((ROOT / "data/datasets/pilot20-overfit-v1/version.json").read_text())
    fonts=ROOT / ".venv/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf"
    pdfmetrics.registerFont(TTFont("Body",str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("BodyBold",str(fonts / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("Body",normal="Body",bold="BodyBold",italic="Body",boldItalic="BodyBold")
    teal=colors.HexColor("#236A72"); ink=colors.HexColor("#182D32"); muted=colors.HexColor("#56656B")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyText2",fontName="Body",fontSize=9.3,leading=13.2,textColor=ink,spaceAfter=8))
    styles.add(ParagraphStyle(name="Title2",fontName="BodyBold",fontSize=25,leading=29,textColor=ink,spaceAfter=10))
    styles.add(ParagraphStyle(name="Section2",fontName="BodyBold",fontSize=15,leading=19,textColor=teal,spaceAfter=12))
    styles.add(ParagraphStyle(name="Sub2",fontName="BodyBold",fontSize=10.7,leading=14,textColor=ink,spaceBefore=9,spaceAfter=5))
    styles.add(ParagraphStyle(name="Small2",fontName="Body",fontSize=8,leading=11,textColor=muted,spaceAfter=7))
    styles.add(ParagraphStyle(name="Cell2",fontName="Body",fontSize=8.4,leading=11,textColor=ink))
    styles.add(ParagraphStyle(name="Head2",fontName="BodyBold",fontSize=8,leading=10.5,textColor=colors.white))
    story=[]
    width=524

    def p(text,style="BodyText2"):
        story.append(Paragraph(text,styles[style]))

    def sub(text): p(text,"Sub2")
    def page(title):
        story.append(PageBreak());p(title,"Section2")
    def pic(path,w=width):
        with PILImage.open(path) as im: h=w*im.height/im.width
        story.append(Image(str(path),width=w,height=h));story.append(Spacer(1,8))
    def table(headers,rows,widths):
        data=[[Paragraph(str(v),styles["Head2"]) for v in headers]]+[[Paragraph(str(v),styles["Cell2"]) for v in row] for row in rows]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),teal),("VALIGN",(0,0),(-1,-1),"TOP"),
                              ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
                              ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
                              ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F0F4F3"),colors.white]),
                              ("LINEBELOW",(0,-1),(-1,-1),.4,colors.HexColor("#CCD8D6"))]))
        story.append(t);story.append(Spacer(1,9))
    def group(mode,head,protocol,views): return a["groups"][f"{mode}/{head}/{protocol}/{views}view"]
    def percent(v): return f"{100*v:.2f}%"

    p("VGGT on sketches<br/>Local MPS benchmark","Title2")
    p("EXPERIMENT RECORD | 6 DECEMBER 2026 | PRETRAINED BASELINE","Small2")
    p("<b>VGGT runs locally on the Mac's MPS GPU, but sketch geometry is less reliable than geometry from the matching RGB renders.</b> This pilot evaluated 20 objects across four input conditions, producing 80 predictions without fine-tuning.")
    table(["Experiment","Configuration"],[
        ["Data","20 G-Objaverse Daily-Used objects; views 00000 and 00003"],
        ["Inputs","RGB renders and deterministic RGB-derived edge maps"],
        ["Model / device","facebook/VGGT-1B; MPS; float32; 518 x 518 pixels"],
        ["Protocol","A alone versus A+B; score the same foreground pixels in A"]],[110,414])
    pic(RUN / "depth-performance.png")
    p("<b>What stands out.</b> Single-sketch depth error is 6.03%, versus 3.77% for RGB and 6.91% for a constant-depth baseline. A second sketch improves the depth head on 17/20 objects, but one 94.6% error raises the overall mean to 8.11%. The point head's mean depth error improves from 6.10% to 4.86%.")
    p("All percentages above are absolute relative depth errors after reference-median scale alignment. They do not measure unaided metric-depth accuracy. The sketches are synthetic edge maps, not hand-drawn examples.","Small2")

    page("01 / Method and quantitative results")
    sub("Data and geometry checks")
    p("The pilot was selected deterministically with seed 42 from mapped Daily-Used objects, excluding assets explicitly labeled Poor-quality. Every view of an object shares one dataset membership. The manifest is named pilot20-overfit-v1 and labels all 20 objects as train, but this run performed inference only; no overfitting or fine-tuning occurred.")
    p("The adapter decodes the release's camera-axis depth, camera basis and focal-length convention. All 40 directional reprojection checks passed. The median of their relative-depth medians was 0.132%. These checks validate conversion and overlap on shared visible surfaces; they do not establish perfect meshes or physical units.")
    sub("Primary scoring rule")
    p("For each object and condition, the depth prediction is scaled by <b>s = median(Z_ref) / median(Z_pred)</b> over the valid reference foreground. AbsRel is the mean of <b>|s Z_pred - Z_ref| / Z_ref</b> over those pixels. Objects receive equal weight. The point-head depth score uses the Z component of its first-camera point map and fits its own scale. Background is excluded using the reference mask. The constant-depth baseline assigns the reference median to every foreground pixel; its mean AbsRel is 6.91%.")
    rows=[]
    for mode,views in [("rgb",1),("rgb",2),("sketch",1),("sketch",2)]:
        d=group(mode,"depth","median",views);q=group(mode,"point","median",views)
        rows.append([f"{mode.upper() if mode=='rgb' else 'Sketch'} / {views} view{'s' if views==2 else ''}",percent(d['mean_absrel']),percent(d['median_object_absrel']),percent(q['mean_absrel']),percent(q['median_object_absrel'])])
    table(["Input condition","Depth head\nMean","Depth head\nMedian object","Point Z\nMean","Point Z\nMedian object"],rows,[132,92,104,92,104])
    p("The two-sketch depth head improves on 17/20 objects; point-head Z improves on 16/20. The depth head's median object improves from 4.86% to 3.14%, despite its worse mean. All metric groups contained 20 objects with zero invalid-prediction failures; large but finite errors remain included.","Small2")
    sub("Runtime and observed GPU allocation")
    rows=[]
    for mode,views in [("sketch",1),("sketch",2),("rgb",1),("rgb",2)]:
        g=group(mode,"depth","median",views)
        rows.append([f"{mode.upper() if mode=='rgb' else 'Sketch'} / {views} view{'s' if views==2 else ''}",f"{g['mean_inference_seconds']:.2f} s",f"{g['max_observed_driver_memory_GiB']:.2f} GiB"])
    table(["Input condition","Mean inference time","Maximum observed driver allocation"],rows,[176,142,206])
    p(f"Model load took {bench['load_seconds']:.1f} seconds; the separate first-view warmup took {bench['warmup_seconds']:.2f} seconds. Timings include transfer of predictions to CPU, but exclude data loading and output compression. Memory is sampled after prediction, includes cached allocations, and is not a peak-memory measurement. Inference memory does not estimate training memory.","Small2")

    page("02 / Scale calibration and interpretation")
    sub("A known distance does not guarantee an accurate reconstruction")
    p("The second protocol selects two reference foreground pixels deterministically using their 3D separation. With reference distance L, it applies <b>s = L / ||P_pred(a) - P_pred(b)||</b>. Both anchor pixels are excluded from subsequent scoring. Depth-head points are unprojected using predicted intrinsics by default; raw point-head outputs are evaluated independently.")
    p("The results below are mean depth AbsRel after this one-distance calibration. They are substantially worse than median alignment. The extra diagnostic keeps predicted depth fixed and substitutes reference intrinsics for depth unprojection.")
    rows=[]
    for mode,views in [("rgb",1),("rgb",2),("sketch",1),("sketch",2)]:
        rows.append([f"{mode.upper() if mode=='rgb' else 'Sketch'} / {views} view{'s' if views==2 else ''}",percent(group(mode,'depth','known_distance',views)['mean_absrel']),percent(group(mode,'point','known_distance',views)['mean_absrel']),percent(a['oracle_intrinsics_diagnostic'][f'{mode}/{views}view']['mean_absrel'])])
    table(["Input condition","Depth + predicted K","Raw point-head Z","Depth + reference K"],rows,[134,130,124,136])
    p("For one sketch, mean error is 136.89% with predicted intrinsics and 138.19% with reference intrinsics. Reference intrinsics therefore do not resolve the observed failure. This does not isolate the cause: incorrect depth variation, selected-anchor conditioning and camera errors can all affect the calibration. A sensitivity analysis with multiple well-conditioned anchor choices is still needed.")
    sub("What this experiment supports")
    p("1. <b>A measurable input-domain gap.</b> RGB outperforms the corresponding synthetic sketches in every mean median-aligned head/view condition.<br/>2. <b>Useful multi-view information, with severe exceptions.</b> Most objects improve with a second sketch, but a single large failure can dominate the average.<br/>3. <b>Separate head evaluation matters.</b> The depth head and point head respond differently to two sketch views.")
    sub("Limits and next experiments")
    p("This is a small pilot using edge maps with no reported confidence intervals, no verified exclusion from VGGT pretraining, and no hand-drawn-sketch evaluation. Depth uses reference foreground masks and oracle alignment. Rendering units are not verified meters. The results establish neither fine-tuning gains nor reliable metric reconstruction.")
    p("Next: verify memorization on the 20-object pilot, then compare depth-only, point-only and joint fine-tuning under equal budgets on a larger object-disjoint dataset. Track mean, median and worst-case errors for both heads. Evaluate anchor sensitivity separately and reserve hand-drawn OpenSketch data for a later domain-transfer test.")
    sub("Primary implementation references")
    p('<link href="https://github.com/facebookresearch/vggt" color="#236A72">Official VGGT implementation</link> | <link href="https://huggingface.co/facebook/VGGT-1B" color="#236A72">VGGT-1B weights</link><br/><link href="https://huggingface.co/datasets/3DAIGC/gobjaverse" color="#236A72">G-Objaverse release</link> | <link href="https://huggingface.co/datasets/3DAIGC/gobjaverse/blob/main/depth_warp_example.py" color="#236A72">Release depth-warp example</link>',"Small2")

    page("03 / Failure case: severe two-view degradation")
    p(f"Object ID: {IDS[0]}","Small2")
    p("This object has the largest single-view sketch-minus-RGB depth error gap among the 20 objects. It is also the worst two-sketch depth-head example. It was selected after evaluation to show a failure, not as a representative average case.")
    pic(ASSETS / "failure-severe.png")
    p("<b>Observed behavior.</b> RGB preserves much of the reference depth gradient. With one sketch, the depth head produces a much flatter surface. With two sketches, the depth head reaches 94.6% AbsRel; point-head Z is less extreme but still has 29.0% error. The latter reverses part of the visible depth structure in this selected example.")
    p("Every depth panel uses its own reference-median alignment, then the same reference-based color scale. Only valid reference foreground is shown. Colors clip to the reference 1st-99th percentile range, so large excursions can saturate; numerical errors retain their full magnitude. All panels use the same foreground crop.","Small2")
    p("The severe result explains why the two-sketch mean can worsen even when 17/20 objects improve. Inspecting and reporting these failures is necessary before drawing conclusions from the average alone.")

    page("04 / Failure cases: lost surface structure")
    p("Two further objects selected by the single-view sketch-minus-RGB error gap. Their RGB-derived edge maps remove cues that are present in the renders; improvement through fine-tuning is a hypothesis, not an established result.")
    pic(ASSETS / "failure-structure.png")
    p(f"<b>Top row: block-like object</b> ({IDS[1]}). The RGB depth-head error is 0.9%, versus 7.9% for the sketch. The reference contains distinct planar depth changes; the sketch prediction smooths away much of that structure.<br/><b>Bottom row: brush-shaped object</b> ({IDS[2]}). RGB error is 3.1%, versus 8.3% for the sketch. The sketch prediction loses visible depth variation.")
    p("Shared depth scale within each row; scales differ between rows. Reference foreground only, with matched crops and reference 1st-99th percentile color limits. These are selected failures, not average performance.","Small2")
    sub("Reproducibility record")
    p(f"Run: mps-baseline-20261206T215716Z<br/>Dataset: pilot20-overfit-v1; version hash {version['version_hash'][:16]}...<br/>Sketch recipe: rgb-canny-white-v1; PyTorch {bench['torch']}; MPS; float32; 518px.<br/>VGGT code commit: {bench['upstream_commit']}<br/>Weight revision: {bench['weights']['revision']}","Small2")
    p("Saved evidence: benchmark.json; sketch/report.json; rgb/report.json; analysis.json; and 80 per-condition NPZ prediction files under the run directory. Reproduce inference with <b>python scripts/benchmark_mps.py</b>; generate analysis with <b>python scripts/analyze_mps.py runs/mps-baseline-TIMESTAMP</b>. The local UI's Evaluations tab reads the reports.","Small2")

    def decoration(c,doc):
        c.saveState()
        c.setStrokeColor(colors.HexColor("#CCD8D6"));c.setLineWidth(.4)
        c.line(44,752,568,752)
        c.setFont("Body",7);c.setFillColor(muted)
        c.drawString(44,763,"VGGT SKETCH GEOMETRY  /  LOCAL BENCHMARK")
        c.drawRightString(568,763,"6 DEC 2026")
        c.line(44,37,568,37)
        c.drawString(44,25,"AI-generated experiment record from saved outputs; not a course-submission draft.")
        c.drawRightString(568,25,f"{doc.page}")
        c.restoreState()
    doc=SimpleDocTemplate(str(OUTPUT),pagesize=(612,792),leftMargin=44,rightMargin=44,topMargin=54,bottomMargin=49,
                          title="VGGT on sketches: Local MPS benchmark",author="AI-assisted experiment record",subject="Pretrained VGGT-1B inference on a 20-object synthetic pilot")
    doc.build(story,onFirstPage=decoration,onLaterPages=decoration)
    print(OUTPUT)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("step",choices=["assets","pdf"]);args=parser.parse_args()
    ASSETS.mkdir(parents=True,exist_ok=True);OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    assets() if args.step=="assets" else pdf()
