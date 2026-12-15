"""Full project report (output/pdf/project-report.pdf): the problem, every model, the data, the pipeline, the metrics,
the VGGT experiment series, the conventional-backbone baselines, multi-view fusion, compute, caveats, glossary.

Numbers come from the teammates' branch worktree-fov-loss-ablations (EXPERIMENTS.md, results/advisor-tables-2026-12-11.md,
results/sketchdata.md, docs/sketch-data-experiments.md, INDEX.md) and from this branch's output/ folders, as of December 14, 2026.
"""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)
from PIL import Image as PILImage

OUT = Path("output/pdf"); OUT.mkdir(parents=True, exist_ok=True)
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontSize=10, leading=14, spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, textColor=colors.HexColor("#333333"))
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, spaceBefore=14, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4, keepWithNext=1)
h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=6, spaceAfter=3, keepWithNext=1)
boxst = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#eef3f8"), borderPadding=6, leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=10)
W = letter[0] - 1.3 * inch
S = []


def P(t, st=body): S.append(Paragraph(t, st))
def H(t, st=h1): S.append(Paragraph(t, st))
def B(items): S.extend(Paragraph(t, bullet, bulletText="•") for t in items)
def box(t): S.append(Paragraph(t, boxst))


def table(data, widths, size=8, right_from=1):
    cs = ParagraphStyle("c", parent=small, fontSize=size, leading=size + 2.4, spaceAfter=0)
    rows = [[Paragraph(str(c), cs) for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde3ea")), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    S.append(t); S.append(Spacer(1, 6))


def fig(path, width=W, caption=None):
    w, h = PILImage.open(path).size
    items = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        items.append(Paragraph(caption, small))
    S.append(KeepTogether(items)); S.append(Spacer(1, 4))


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.grey)
    canvas.drawRightString(letter[0] - 0.65 * inch, 0.45 * inch, f"cos429-vggt-sketch-depth project report, page {doc.page}")
    canvas.restoreState()


# ----------------------------------------------------------------------------------------------------------------------
# Title page
S.append(Spacer(1, 1.2 * inch))
P("Depth from a single sketch", ParagraphStyle("t", parent=ss["Title"], fontSize=26, leading=32))
P("Fine-tuning VGGT on synthetic drawings, conventional-backbone baselines, and multi-view fusion", ParagraphStyle("st", parent=body, fontSize=13, leading=18, alignment=1, textColor=colors.HexColor("#444444")))
P("COS 429 project report. State of the repository cos429-vggt-sketch-depth on December 14, 2026.", ParagraphStyle("st2", parent=small, alignment=1))
S.append(Spacer(1, 0.4 * inch))
box("<b>The one-sentence version.</b> We ask whether a large pretrained 3-D vision model (VGGT) can be taught to read depth from a "
    "line drawing by fine-tuning it on synthetic sketches whose exact depth we know, we measure the result on real human sketches, "
    "and we compare it with small conventional networks trained from scratch on the same task.")
P("<b>How to read this document.</b> Sections 1 to 5 explain the problem, the models, the data, the pipeline and the metrics; nothing "
  "there needs prior knowledge beyond an undergraduate computer-vision course. Sections 6 to 8 give every result: the VGGT experiment "
  "series (about forty fine-tuning runs), the backbone baselines at 500 and 10,000 training objects, and the multi-view extension. "
  "Sections 9 to 11 cover how the work was run, what to be careful about, and a glossary. The appendix lists every experiment ID.")
S.append(Spacer(1, 0.2 * inch))
table([["Section", "Contents"],
       ["1", "The problem and the point of the project"],
       ["2", "The models: VGGT-1B, the four conventional backbones, the fusion module"],
       ["3", "Data: 3-D sources, sketch styles, every augmentation in detail, the human test sets, how the input style evolved"],
       ["4", "The pipeline step by step, from download to report"],
       ["5", "Metrics and statistics"],
       ["6", "VGGT results: early suites, E / A / F / G / V / H / D series, analyses"],
       ["7", "Conventional-backbone baselines at 500 and 10,000 objects"],
       ["8", "Multi-view fusion at 500 and 10,000 objects"],
       ["9", "Compute and engineering"],
       ["10", "Caveats, open questions and what comes next"],
       ["11", "Glossary"],
       ["A", "Appendix: every experiment ID in one table"]], [0.8 * inch, W - 0.8 * inch], size=9)
S.append(PageBreak())

# ----------------------------------------------------------------------------------------------------------------------
H("1. The problem and the point of the project")
P("A product designer's first drawing of an object is a few pen strokes on paper: an outline, a couple of creases, maybe a box and "
  "some perspective guide lines. People read 3-D shape from such a drawing without effort. Computers do not. The task we study is "
  "<b>monocular depth from a sketch</b>: given one line drawing of an object, predict a depth map, that is, for every pixel on the object, "
  "how far that surface point is from the camera.")
P("Why this is hard: a sketch has no shading, no texture and no colour, which are the cues photo-based depth networks rely on. It also has "
  "lines that are not geometry at all (construction scaffolds, guide lines, hatching), and human drawings add gaps, overshoots and "
  "wobble. Finally, there is almost no training data: nobody has a large set of human sketches with true depth.")
H("1.1 The idea", h2)
P("VGGT (Visual Geometry Grounded Transformer, Wang et al., CVPR 2025) is a one-billion-parameter model that takes one or more photos "
  "and directly outputs cameras, depth maps, point maps and point tracks. It was trained on a very large mix of 3-D datasets and already "
  "has strong geometric knowledge. Our bet is that this knowledge survives a change of input style: if we show VGGT sketches instead of "
  "photos, and nudge its weights with sketches whose depth we know exactly, it should become a good sketch-to-depth model, better than "
  "anything we could train from scratch.")
P("Where does labelled sketch data come from? We make it. We take 3-D objects with rendered depth maps, draw synthetic line drawings "
  "of them in several styles, and train on the pair (drawing, exact depth). Only the input is synthetic; the labels are the renderer's "
  "ground truth. Then we test on two sets of <b>real human sketches</b> that have 3-D ground truth, which the model never sees in training.")
H("1.2 The questions", h2)
B(["<b>Q1.</b> Does fine-tuning VGGT on synthetic sketches improve its depth on real human sketches, compared with the untouched pretrained model?",
   "<b>Q2.</b> What matters most when it does: the training data (which 3-D source, which drawing style, how many views and objects, the field of view, augmentations) or the training objective (extra losses and heads)?",
   "<b>Q3.</b> Is a 1-billion-parameter geometry model necessary? How far do ordinary ImageNet-style backbones (VGG-16, ResNet-50, DINOv2) with a small depth decoder get on the same task, and what do they need to get there?",
   "<b>Q4.</b> VGGT's defining ability is combining several views. Does giving a model two or four sketches of the same object from different cameras help, and does a small VGGT-style fusion module learn to use the second view?"])
H("1.3 The answers in brief", h2)
box("<b>Q1: yes.</b> On the main human test set (DifferSketching, held-out split) depth-order accuracy rises from 72.6% (pretrained) to 78.7% "
    "with the baseline recipe and to 83.2% with the best run; surface-normal error falls from 36.8° to 29.6° in the best shape-oriented run. "
    "On the smaller OpenSketch test, however, no run beats the pretrained model (79.4%), a finding we take seriously in section 6.<br/>"
    "<b>Q2: data variety, not volume or losses.</b> Mixing three 3-D sources (+3.3 points), drawing augmentations (+3.2), a varied field of view "
    "(2 to 3° better normals) and spreading training views around the object all helped. Twice the objects gave about one point; 20 views per object "
    "gave nothing; the five extra losses and heads moved results by at most about one point. A label-free line-consistency loss gave the best "
    "ordering so far (83.2%) but is one seed away from being confirmed.<br/>"
    "<b>Q3: the gap is large but shrinks with data.</b> With 500 training objects the best backbone (frozen DINOv2-S plus a 0.49 M-parameter decoder) "
    "reaches 70.0% ordering versus 79.5% for pretrained VGGT. With 10,000 objects a fully fine-tuned ResNet-50 reaches 77.1%. Self-supervised "
    "DINOv2 features transfer best to real drawings; ImageNet pretraining roughly doubles what VGG-16 learns from 500 objects.<br/>"
    "<b>Q4: a little at 500 objects, more at 10,000.</b> A two-layer frame/global attention fusion over backbone tokens gains about one ordering point from a second view "
    "when trained on 500 objects and about two points, with much better cross-view agreement, when trained on 10,000; an ablation shows it does read the other view. VGGT itself gains ~7 points from a second "
    "synthetic view but nothing on human drawings, which are single-view by nature.")

H("1.4 Why drawings of this kind: the designer's sketch", h2)
P("The project is about a particular kind of drawing. A designer's or an architect's concept sketch is not a scribble: it is <b>constructed</b>. The designer first "
  "draws a bounding box in perspective, then axes and guide lines toward the vanishing points, then the object's edges inside that scaffold, often including "
  "hidden edges as faint see-through lines, and finally shading or hatching. The construction is there precisely so that proportions and foreshortening come out "
  "right: the drawing is meant to be geometrically faithful, to scale up to the unknown overall size. That is the central bet of the project. If the lines of a "
  "constructed sketch encode perspective and relative proportion, then depth up to a global scale is recoverable from the lines alone, and a model with a strong "
  "prior about how 3-D shapes project to images should be able to read it.")
P("This also fixes what the model can and cannot deliver. No drawing says how big the object is in metres, so every target and every metric is defined up to a "
  "global scale (section 4.4 and 5): we ask for the right shape and the right ordering of surfaces, not metric distance. It also tells us what the training data must "
  "contain. Clean outlines of visible edges, which is what Canny edges and photo-to-drawing GANs produce, are not what designers draw. The evidence that made this "
  "concrete came from the early VGGT runs, summarised in the teammates' data plan:")
table([["Observation", "Numbers"],
       ["More training objects help on synthetic sketches", "depth head, 5 epochs: ordering +2.3 points with 500 objects, +5.4 with 10,000"],
       ["But not on real designer drawings", "the same runs on OpenSketch: +0.0 and -2.2; an unfrozen-backbone run -2.9 (95% CI -5.5 to -0.5)"],
       ["The gap is mostly how the drawing looks", "re-drawing OpenSketch sketches through Informative Drawings before scoring recovers half to most of the drop (-3.0 to -1.1; -2.3 to -0.4)"],
       ["Style variety was the only thing that helped", "mixing 50% Canny into training: +0.2 on original drawings, +1.0 on translated ones"]],
      [2.4 * inch, W - 2.4 * inch], size=8)
P("Reading: the bottleneck was the <b>distribution of drawings</b>, not the number of objects. Designer sketches are built from things the early training data never "
  "showed: construction and scaffold lines, see-through outlines, overdrawn and overshooting strokes with varying pressure, hatching. The response was to generate "
  "exactly those elements from the 3-D labels we already had (section 3.2 and 3.5), keeping the depth exact while making the input look like what a designer draws, "
  "and then to test on real human sketches only. A side question follows naturally and is answered in section 6: do construction lines help the model or distract it? "
  "Human sketches in the test sets differ on this (DifferSketching has none, OpenSketch has them), which is why both are kept.")
# ----------------------------------------------------------------------------------------------------------------------
H("2. The models")
H("2.1 VGGT-1B", h2)
P("VGGT is a transformer that maps a sequence of N images to 3-D quantities in a single forward pass, without iterative optimisation. "
  "Its parts, in the order data flows through them:")
B(["<b>Patch embedding.</b> Each image (518 x 518 pixels, VGGT's native size) is cut into 14 x 14 patches and embedded by a DINOv2 ViT-L encoder, "
   "giving 37 x 37 = 1,369 patch tokens per image. A learned <i>camera token</i> and a few <i>register tokens</i> are prepended to each frame's tokens; "
   "the first frame's camera token is a special one that marks it as the reference view.",
   "<b>Aggregator.</b> 24 transformer blocks of <i>alternating attention</i>: each block first runs <i>frame attention</i>, where tokens attend only within "
   "their own image, then <i>global attention</i>, where the tokens of all images attend to each other. Frame attention builds per-image features; "
   "global attention is where correspondence between views is found. With a single input image the global step degenerates to a second frame step, "
   "so the model works for N = 1 as well. The output of frame and global branches is concatenated, giving 2,048-dimensional tokens.",
   "<b>Camera head.</b> Reads each frame's camera token and predicts, through four refinement steps, the camera pose (rotation, translation) and "
   "field of view relative to the reference frame.",
   "<b>Depth head and point head.</b> Two DPT-style (Dense Prediction Transformer) decoders that fuse tokens from several intermediate aggregator layers, "
   "upsample them back to pixel resolution, and output a per-pixel depth map (depth head) or a per-pixel 3-D point in the reference frame (point head). "
   "Each also outputs a per-pixel <i>confidence</i>, used by the loss to down-weight pixels the model cannot predict.",
   "<b>Track head.</b> Predicts correspondences across frames for query points. Never used or trained in this project."])
P("In total about 1.2 billion parameters. Public weights are pinned to a specific upstream commit and are loaded through a thin wrapper "
  "(<i>sketch_depth/model.py</i>) that selects which parameters train, runs only the heads a given mode needs, and defines the losses.")
H("What we train, and why so gently", h3)
P("All current VGGT runs train two parts: the <b>aggregator</b> (the 24 attention blocks) and the <b>depth head</b>. Everything else, including the DINOv2 "
  "patch embedding, is frozen and verified bit-identical after training. The learning rate is tiny, 1e-6, with AdamW, weight decay 0.01, gradient "
  "clipping at norm 1.0, bfloat16 mixed precision, and <b>one sketch per optimizer update</b> (batch size 1, no accumulation). Training runs for "
  "20,000 or 50,000 updates. The reasoning: the earliest experiments trained only the depth head at 1e-5 and improved synthetic scores but not human "
  "ones; a full-backbone run at a higher rate improved in-domain normals but cost about 3 points on human drawings. A very low rate on the whole "
  "transformer lets the model adapt to the sketch style while keeping its pretrained geometry.")
H("The loss", h3)
P("VGGT's official depth loss is used unchanged as the base term. For each pixel it combines (a) a <b>confidence-weighted regression</b> term, where the "
  "absolute error between predicted and true depth is multiplied by the predicted confidence and a penalty discourages the model from simply "
  "predicting low confidence everywhere, and (b) a <b>multi-scale gradient</b> term that compares horizontal and vertical depth differences at several "
  "resolutions, which keeps edges sharp and surfaces smooth. Depth is normalised per scene before the loss (section 4.4), so the model learns shape "
  "up to scale. Several optional terms were added in the A and D series (section 6.3 and 6.7); their weights were set by gradient calibration, "
  "measuring each term's gradient magnitude against the base loss and scaling it to contribute about half as much.")
H("Extra heads added by the project", h3)
P("A small <b>mask head</b> (LayerNorm plus a linear layer on the last aggregator tokens, predicting a 14 x 14 patch of object/background logits, initialised to zero) "
  "was added for the E2/E4/E6/E8 arms. It is trained with class-balanced binary cross-entropy against the object mask and comes with a <i>background hinge</i> "
  "that pushes background pixels farther than the farthest object depth. It lives outside the vendored VGGT code.")

H("2.2 The four conventional backbones", h2)
P("The backbone baselines ask Q3. All four share the same recipe: a backbone turns the 518 x 518 sketch into a coarse feature map, an identical small "
  "convolutional <b>depth decoder</b> (a 1 x 1 projection to 256 channels, three upsample-and-convolve stages 256 to 128 to 64 to 32, a 1 x 1 output "
  "convolution, exponential activation so depth is positive, bilinear resize to 518 x 518) turns the map into a depth map, and the loss is a masked L1 on "
  "scene-normalised depth plus a gradient term (weight 0.5), a simplified cousin of VGGT's loss without the confidence term. They differ only in the backbone "
  "and whether it starts with knowledge.")
table([["Model", "What it is", "Features out", "Trainable params", "Starts with"],
       ["VGG-16, ImageNet", "2014 Oxford CNN: 13 stacked 3 x 3 convolutions with max-pooling, used up to conv5_3; classifier dropped", "512 ch at 1/16", "15.2 M (all)", "torchvision ImageNet-1k classification weights"],
       ["VGG-16, random init", "The identical architecture with random weights; same seed, data, schedule", "512 ch at 1/16", "15.2 M (all)", "nothing: the controlled partner of the row above"],
       ["ResNet-50, ImageNet", "2015 Microsoft CNN: 50 layers of bottleneck residual blocks with skip connections, batch-norm; up to layer4", "2,048 ch at 1/32", "24.4 M (all)", "torchvision IMAGENET1K_V2 weights"],
       ["DINOv2 ViT-S/14, frozen", "2023 Meta vision transformer, 22 M params, trained by self-supervision on 142 M curated images; patch tokens reshaped to a 37 x 37 map", "384 ch at 1/14", "0.49 M (decoder only)", "DINOv2 weights, kept frozen"]],
      [1.15 * inch, 2.5 * inch, 0.8 * inch, 0.85 * inch, 1.5 * inch], size=7.5)
P("<b>Why these four.</b> The VGG pair isolates the value of pretraining: same capacity, same budget, only the initial weights differ. ResNet-50 is the modern CNN "
  "counterpart, deeper, with more parameters but a coarser output grid. DINOv2 is the odd one out: its features are known to encode depth and geometry well "
  "enough that a linear probe can read them, VGGT itself uses a DINOv2 encoder, and freezing it tests whether good features alone, with a tiny decoder, are "
  "enough. The frozen/trainable asymmetry is deliberate and is reported with parameter counts.")
P("<b>Why DINOv2 is listed at 0.49 M parameters.</b> That is the trainable count. The backbone is 22 M parameters but frozen, so the run optimises only the decoder. "
  "Larger DINOv2 variants (B: 86 M, L: 300 M, g: 1.1 B) would only change the decoder's input width and are an obvious follow-up; the small one was chosen for "
  "the one-day budget of the original comparison.")
P("<b>Training budget.</b> 500-object runs: 10 epochs over 500 objects at batch 8, one random view per object per epoch, 630 updates, learning rate 1e-4 with cosine "
  "decay, AdamW, weight decay 0.01, seed 20261207, Apple-silicon GPU (MPS). 10,000-object runs: 5 epochs, 6,250 updates, same hyperparameters. Checkpoint "
  "selection uses the 20 validation objects (median-aligned AbsRel); the test set and the human sets never select anything.")

H("2.3 The multi-view fusion module", h2)
P("To ask Q4 without touching VGGT, a miniature of VGGT's aggregator was built on top of the backbones (<i>sketch_depth/multiview.py</i>, class MultiViewDepthNet):")
B(["<b>Shared per-view encoder.</b> Every view goes through the same backbone, exactly as in the single-view model. Nothing in the backbone knows about other views.",
   "<b>Tokens.</b> A 1 x 1 convolution projects each view's feature map to 256 channels; the map is flattened into tokens; a fixed 2-D sine/cosine position code is added; "
   "a learned <i>reference-view</i> embedding is added to view 0's tokens and a second learned embedding to all other views. This mirrors VGGT's convention that the "
   "first frame defines the reference camera.",
   "<b>Alternating attention.</b> Two layers, each a <i>frame</i> block (attention within a view) followed by a <i>global</i> block (attention across all views of the object). "
   "4 heads, width 256, MLP 1,024, pre-norm, GELU; 3.29 M parameters. With one view the global block degenerates to a frame block, so the same weights serve 1, 2 or 4 views.",
   "<b>Shared decoder.</b> Each view's fused token grid is reshaped to a map and decoded by the same small depth decoder, one depth map per view."])
P("Training interleaves 1-view batches (8 objects) and 2-view batches (4 objects, pairs that pass the dataset's reprojection checks), so every update sees 8 images and "
  "the model learns both regimes; 6 epochs, 1,128 updates. Selection: AbsRel of view 0 under 2-view input on the validation objects. Four-view input is never seen "
  "in training; it tests whether the attention extrapolates to longer sequences, as VGGT is also evaluated on more views than it saw per batch. Cameras are never model input.")

# ----------------------------------------------------------------------------------------------------------------------
S.append(PageBreak())
H("3. Data")
H("3.1 Sources of 3-D objects", h2)
P("Every training example is one rendered view of a 3-D object: an RGB render, an exact depth map, an object mask, and the camera (intrinsics and pose). "
  "The drawing shown to the model is made from these (section 3.2); the depth map is the label.")
table([["Source", "Objects train / val / test", "Views per object", "Labels", "Used by"],
       ["G-Objaverse, Daily-Used category (Objaverse objects rendered by the G-buffer Objaverse project)", "500 / 20 / 210 (v1), 1,000, 10,000, 20,000: nested, so each larger set contains the smaller one; val and test fixed", "4 neighbouring cameras: azimuths 0°, 15°, 30°, 45° at one elevation, a 45° wedge of each object", "exact depth, normals, camera, mask from the dataset's renders", "every suite; E3 baseline"],
       ["G-Objaverse 12-view", "10,000 (val/test keep 4 views)", "12: every 30° around the object", "as above", "E11, H2, H3"],
       ["ABO (Amazon Berkeley Objects), rendered by us in Blender", "6,088 / 20 / 200", "4: azimuths 90° apart ± 15°, elevation 0 to 45°", "depth by ray casting, normals, camera, mask", "E5, E6, mixes E7 to E9, H1, H8"],
       ["CAD2Sketch (Haehnlein et al., 2022)", "1,990 / 20 / 200", "3 three-quarter views", "release has sketches and normal maps; we ray-cast depth and masks from the CAD mesh and check against the normals", "E1, E2, mixes"],
       ["CAD2Sketch meshes re-rendered (c2sfix, c2sfov)", "same meshes", "4", "Blender ray casting", "F1, F2, H8"],
       ["G-Objaverse meshes re-rendered (gobjfix, gobjfov)", "10,230 meshes from Objaverse on Hugging Face", "4", "Blender ray casting", "F3, F4, H5, H8"]],
      [1.6 * inch, 1.5 * inch, 1.35 * inch, 1.35 * inch, 1.0 * inch], size=7.2)
P("Splits are always by object, so a test object is never seen from any view. G-Objaverse files are downloaded from the dataset's Alibaba Cloud storage bucket "
  "(<i>sketch_depth/source.py</i>), one 512 x 512 RGB PNG, one camera JSON and one depth EXR per view, and every file's SHA-256 is recorded in an index. "
  "The re-rendered sets exist to control the <b>field of view</b>: G-Objaverse's cameras all use a fixed 39.6° FOV, whereas human sketches of objects correspond "
  "to about 24°; the <i>fov</i> variants draw the FOV from 15 to 55° per view and move the camera to keep the framing.")
P("<b>Dataset versions</b> are frozen manifests in git (<i>data/datasets/&lt;name&gt;/objects.csv</i> and <i>version.json</i>): object ids, the source path, the split, the "
  "view ids, a seed, the parent version, and a hash of the CSV. Raw pixels never enter git. A version can also name a <b>drawing cache</b> (section 3.2), which fixes "
  "the exact drawing of every view.")

H("3.2 Sketch styles", h2)
fig(OUT / "project-styles.png", W, "One validation object in every input style used in the project, with its depth label. Left to right: the RGB render, Canny edges, an Informative Drawings contour, a procedural design sketch with scaffold and guide lines, true depth.")
B(["<b>Canny edges</b> (first geometry suite only). OpenCV Canny on the render, a crude stand-in for a line drawing. Captures silhouettes and texture edges alike.",
   "<b>Informative Drawings</b> (Chan et al., 2022; learning-rate and recipe suites, and the 500-object backbone baselines). A GAN that turns a photo into a line drawing. "
   "We use the <i>contour_style</i> checkpoint at 512 px; the <i>opensketch_style</i> checkpoint was avoided because OpenSketch drawings were in its style-training set, which "
   "would leak the test style into training. Clean, complete outlines with a few interior lines.",
   "<b>Procedural design sketches</b> (<i>sketch_depth/design_sketch.py</i>; the E, A, F, G, V, H, D series and the 10k backbone runs). Drawn from each view's true depth, mask, camera and the "
   "object's 3-D bounding box, so they contain no human strokes at all. Elements are switched on at random per drawing: feature lines (silhouette and depth "
   "discontinuities always; creases where normals turn more than about 35°, in 85% of drawings); the 12 edges of the bounding box including hidden ones (85%); "
   "perspective guide lines from box corners toward vanishing directions (60%); box centre axes (50%); and a pen model with wobble, 1 to 3x overdraw, gaps, "
   "overshoot, pressure and width variation. Line darkness never encodes depth. Each view's drawing is seeded by its object/view key and frozen in the cache, so "
   "every epoch sees the same drawing unless the re-draw augmentation is on.",
   "<b>CAD2Sketch release drawings</b> (E1, E2 only). Five styles, one chosen at random per view each epoch. Four of the five copy stroke shapes from OpenSketch's own "
   "drawings, so OpenSketch scores of CAD2Sketch-trained models are contaminated and are not used for conclusions."])

H("3.3 Augmentations: what each one does, exactly", h2)
P("There is no generic image augmentation anywhere (no flips, crops, colour jitter): a flip would silently break the pairing between a drawing and its camera. Instead, "
  "variation is created in ways that keep drawing, depth, mask and camera mutually consistent (<i>sketch_depth/augment.py</i>). Each is applied per view, seeded by "
  "object, view and epoch, with the probability listed; they are off by default and switched on by the config.")
table([["Name (arm)", "What it does", "Settings used", "Labels"],
       ["re-draw (G1, all H)", "A fresh design sketch each epoch from the same depth, mask and camera, so the random choice of scaffold, guides, axes and pen style differs every epoch instead of being frozen in the cache", "always on when enabled", "unchanged"],
       ["strokes (G2, all H)", "Line-quality perturbation of the drawing only: thicker lines (p 0.5), a 5 to 25% random subset of connected strokes dropped (p 0.5), slight blur (p 0.3), overall opacity scaled by 0.6 to 1.0", "p 0.7", "unchanged; dropped strokes remove evidence but never move a line"],
       ["homography (G3, all H)", "A virtual camera rotation about the camera centre, up to 10° yaw/pitch and 10° roll, zoom 0.85 to 1.15, principal-point shift up to 5%. The drawing is warped by H = K' R K^-1; depth is recomputed exactly as the z of the rotated 3-D points; pose and intrinsics are updated. Skipped if too little of the object stays in view", "p 0.7", "recomputed exactly"],
       ["style mix (G4, G6)", "With probability p, the Informative Drawings version of the same view is used instead of the design sketch, so the model sees two drawing styles of one geometry", "p 0.3 (G4), 0.2 (G6); not used in H", "unchanged"],
       ["hatching (G5, all H)", "Parallel shading strokes on the darker side of the object: a random light direction is chosen, the true normals give the shaded regions, strokes are laid at 6 to 12 px spacing with 25 to 55% opacity", "p 0.5 (G5), 0.4 (H)", "unchanged"],
       ["novice (H6)", "Outline gaps covering 5 to 30% of the silhouette, plus 2 to 12% stray strokes off the object within 40 px, imitating what the cue analysis found novices do", "p 0.6", "unchanged"],
       ["ink (H7)", "Darker ink: contrast gain 1 to 5x, and in 35% of cases pure black strokes, to match DifferSketching's near-black registered strokes", "p 0.7", "unchanged"],
       ["construction (H7)", "With re-draw on, only this share of drawings keeps construction lines; the rest get feature lines only", "keep 0.5", "unchanged"]],
      [1.0 * inch, 3.2 * inch, 1.3 * inch, 1.3 * inch], size=7.2)
P("\"Four augmentations\", the recipe of every H arm, is re-draw + strokes (0.7) + homography (0.7) + hatching (0.4). A smooth warp of the sketch alone, to mimic novices' "
  "perspective errors, was considered and dropped: it would misalign the drawing from its depth. The camera homography replaces it, since a rotated camera is a real "
  "camera and the labels can be recomputed. Why this list and not, say, random erasing: each item corresponds to a measured difference between training drawings and "
  "human drawings (section 6.9), so each augmentation is a hypothesis about what the model needs to be robust to.")
H("3.5 How the input style evolved, and why", h2)
P("The project went through three drawing styles, each chosen to fix a failure of the previous one.")
B(["<b>Canny edges (geometry suite, first week).</b> The cheapest possible line drawing: OpenCV edges of the render. It let the first ten-condition suite run on 500 and 1,000 "
   "objects and showed that VGGT reads sketches at all (74.6% ordering pretrained on Canny, 92.1% on the photo), that a second view helps on synthetic data, and that "
   "cross-view camera estimation from sketches is poor (64 px reprojection error versus 14 px for photos). But Canny edges are nothing like a drawing: every texture "
   "boundary becomes a line, silhouettes are broken, and there is no stroke character.",
   "<b>Informative Drawings (learning-rate and recipe suites; backbone baselines).</b> A photo-to-drawing GAN (Chan et al., 2022) produces clean, closed contours with the "
   "look of pen on paper. Pretrained VGGT immediately scored better on them than on Canny (79.5 vs 74.6), and head-only fine-tuning reached 81.6 in-domain. The "
   "<i>contour_style</i> checkpoint was chosen deliberately over <i>opensketch_style</i>, whose training set included OpenSketch drawings and would have leaked the test "
   "style. The failure: fine-tuning on these drawings improved synthetic scores and left OpenSketch unchanged or worse, and the data-plan evidence (section 1.4) showed "
   "why. Informative Drawings are outlines of visible edges, with 0% of their ink off the object; designer sketches are constructed from scaffolds and guides.",
   "<b>Procedural design sketches (everything from E3 on, and the 10k backbone runs).</b> Rather than find a generator that imitates designers, the drawing is built from "
   "the labels: feature lines from depth discontinuities and creases, the projected 3-D bounding box, perspective guide lines, axes, and a parametric pen model. "
   "This has three advantages. The labels stay exact because only the input changes. No human strokes enter training, so the human test sets stay clean. And every "
   "element is a switch, so the data can be varied deliberately (the G and H series) instead of being whatever a GAN produces. The cost is that the construction lines "
   "are generic, box and axes inferred from the final geometry, rather than the step-specific guides a designer would draw for a particular shape.",
   "<b>What was considered and not used.</b> CAD2Sketch's release drawings are the most designer-like construction lines available, but four of its five styles copy "
   "OpenSketch strokes, so they appear only in E1/E2 and in the source mix, and their OpenSketch scores are flagged. Diffusion re-drawing (section 6.9) can add "
   "human-like variety but moves lines unless constrained, and was shelved. See-through hidden outlines were planned but need more views per object."])

H("3.4 The human test sets", h2)
P("<b>DifferSketching</b> (the main human benchmark since December 10). 3,010 human sketches of 125 3-D models by novices and professionals, each with the camera fitted "
  "and the strokes registered onto the model, so dense true depth exists at the fitted camera. Split by 3-D model into a <b>selection</b> split (42 models, 1,030 sketches, used "
  "for every mid-run check and checkpoint choice) and a <b>held-out</b> split (83 models, final reporting only). Scores are averaged over the sketches of a model, then over "
  "models, and broken down by category and by novice versus professional. The ABO models that appear in DifferSketching are excluded from the ABO training set.")
P("<b>OpenSketch</b> (Gryaditskaya et al., 2019). 105 designer drawings of 12 product designs, with sparse 3-D landmarks from fitted cameras. The score is <b>landmark depth "
  "ordering</b>: the fraction of landmark pairs whose predicted depth order matches the fitted one, averaged over drawings within a design and then over the 12 designs. "
  "Two viewpoints exist (v1 and v2). OpenSketch is small (12 designs), so differences under one or two points are noise. It is never trained on.")
P("<b>In-domain test.</b> Each dataset version's own 210 test objects, drawn in the training style, view 0. Measures fitting; the human sets measure transfer.")
P("<b>Leakage checks.</b> No human sketch is ever trained on; the sketch generator used for the backbone runs does not know OpenSketch; CAD2Sketch's borrowed strokes are "
  "flagged; DifferSketching's models are removed from ABO; the 210 development test objects were inspected during earlier VGGT work, so they are labelled a development "
  "set rather than a blind one.")

# ----------------------------------------------------------------------------------------------------------------------
H("4. The pipeline, step by step")
fig(OUT / "overview-pipeline.png", W, "The pipeline. Steps 1 to 4 and 6 to 9 are shared; step 5 is either the VGGT path or the backbone path.")
H("4.1 Get the 3-D data and index it", h2)
P("<i>sketch-depth prepare &lt;version&gt; --fetch</i> downloads the RGB, camera and depth files for every object in a version's manifest, verifies each file's SHA-256, "
  "reads the camera JSON into intrinsics and a camera-to-world matrix, and runs quality checks: the depth must be finite and positive on the mask, the foreground must "
  "be large enough, and for view pairs the <b>reprojection check</b> warps one view's depth into the other with the ground-truth cameras and demands agreement; pairs that "
  "fail are excluded from multi-view training. The result is one index JSON per object under <i>data/index/</i>. Downloading is resumable.")
H("4.2 Build a dataset version", h2)
P("A version script shuffles candidate objects with a fixed seed, applies the QC filter, assigns train / validation / test by object, and writes the manifest. Larger "
  "versions are nested: the 10k set is the 1k set's 1,000 training objects plus the next 9,000 passing QC, with validation and test unchanged. For design-sketch versions, "
  "<i>scripts/prepare_*.py</i> draws every view once at 512 px, stores the PNGs and a manifest with the recipe's code hash, and records that cache in <i>version.json</i>. "
  "The Blender pipelines (<i>scripts/render/</i>, <i>scripts/abo/</i>) render new meshes into the same layout, including the varied-FOV variants.")
H("4.3 The loader", h2)
P("<i>sketch_depth/data.py</i>, class SketchDataset. For a requested object and view it: composites the RGBA render on white; reads the depth EXR and mask; decodes the "
  "camera; resizes everything to 518 x 518 with the intrinsics adjusted; builds the input image according to the input mode (Canny on the fly, a pre-rendered "
  "Informative Drawing, the cached design sketch, or the RGB itself for the photo ceiling); applies any augmentations, seeded by object, view and epoch; and returns "
  "the image, the depth, the mask, the intrinsics and the pose. In training mode it picks one random view per object per epoch (seeded), so an epoch is one pass "
  "over objects, not over views. In mixed-source training (E7 to E9, H series) a sampler first picks a source, by object count or with equal weight, then an object.")
H("4.4 The depth target", h2)
P("Depth is scene-normalised before training: the valid 3-D points of the first view are unprojected, their mean distance from the camera is the scale, and every "
  "depth is divided by it. The model therefore learns shape up to a global scale, which is the only thing a single drawing can determine. The same scale ambiguity "
  "is why every metric aligns the prediction to the ground truth by the median (section 5) before scoring.")
H("4.5 Training", h2)
P("<b>VGGT path</b> (<i>sketch_depth/train.py</i>): load the pinned VGGT-1B, select trainable parameters by glob patterns from the config (aggregator.* and depth_head.*), "
  "attach the mask head if requested, and loop: one sketch per update, forward through the aggregator and the needed heads only, compute the base depth loss plus any "
  "configured extra terms, backward, clip, step. Every 10,000 updates a weights-only snapshot is written; the resumable checkpoint with optimizer state is 11 GB. "
  "A config is a JSON file under <i>configs/sketchdata/&lt;ID&gt;.json</i>; every key has a default in <i>train.py</i>. All runs log to Weights &amp; Biases.")
P("<b>Backbone path</b> (<i>sketch_depth/backbone_train.py</i>): build the backbone and decoder, AdamW with cosine decay, batch of 8 views, masked L1 plus gradient loss, "
  "validate every epoch on the 20 validation objects (equal-object mean of median-aligned AbsRel), keep <i>best.pt</i> and <i>last.pt</i>, log every step to "
  "<i>metrics.jsonl</i>, and write <i>run.json</i> with the config, seed, parameter counts, dataset hash, library versions and wall-clock. The multi-view trainer "
  "(<i>multiview_train.py</i>) follows the same layout.")
H("4.6 Prediction and scale alignment", h2)
P("At evaluation the model sees a sketch and outputs a positive depth map. Inside the reference object mask the prediction is multiplied by median(true depth) / "
  "median(predicted depth). This <b>oracle median alignment</b> uses the ground truth, so every depth metric is a shape score, not a metric-size score. A flat plane at the "
  "median depth is the trivial baseline against which AbsRel must be read.")
H("4.7 Scoring", h2)
P("VGGT arms run four stages after training (<i>scripts/aws/run_e.sh</i>, <i>scripts/run_ds.sh</i>): verify that frozen weights are bit-identical, slim the checkpoint, score "
  "the in-domain test, score OpenSketch views 1 and 2, score DifferSketching on both splits, for the depth head and the point head separately. Every 10k snapshot is scored "
  "on the DifferSketching selection split; the best one is scored once on held-out; a snapshot only counts as best if it is no worse than pretrained by more than 0.01 "
  "AbsRel and 2° of normals; both the final checkpoint and the best snapshot are reported. Backbone runs score the in-domain test (<i>eval_backbone.py</i>) and OpenSketch "
  "(<i>benchmark_opensketch.py --backbone-checkpoint</i>); their human-set scores never select anything.")
H("4.8 Reporting", h2)
P("<i>scripts/export_results.py</i> flattens every run's result files into <i>results/all-results.json</i> and the generated tables; <i>scripts/bootstrap_vs_baseline.py</i> "
  "computes paired bootstraps between arms from per-sketch scores; <i>scripts/report_backbones.py</i> and <i>report_multiview.py</i> build the backbone and multi-view tables, "
  "learning curves and qualitative grids. The written conclusions live in <i>results/advisor-tables-2026-12-11.md</i>; <i>EXPERIMENTS.md</i> is the one-table index.")

# ----------------------------------------------------------------------------------------------------------------------
H("5. Metrics and statistics")
P("All depth metrics are computed on view 0 inside the reference object mask after median alignment. Code: <i>sketch_depth/shape_metrics.py</i>.")
table([["Metric", "Question it answers", "How it is computed", "Reference values"],
       ["Depth-order accuracy (\"ordering\")", "Does the model know which of two points is closer?", "20,000 fixed pixel pairs per object (seeded), only pairs whose true depth gap exceeds 1% of the visible diagonal; a pair counts if the predicted order matches; ties count as wrong. Scale-free.", "chance 50%; flat plane 0% (all ties); pretrained VGGT on photos 92%"],
       ["AbsRel", "How far off is the depth, relative to the true depth?", "mean of |pred - true| / true after median alignment, as a percentage or a fraction", "flat plane 6.62% on the G-Objaverse test set; 0 is perfect"],
       ["Normal error", "Is the surface orientation right?", "normals derived from the depth map with the reference intrinsics (5 x 5 stencil), angle to the true normals, mean in degrees; pixels across depth jumps excluded", "lower is better; photos give about 14.5°"],
       ["OpenSketch landmark ordering", "On real designer drawings, is the depth order of known 3-D landmarks right?", "landmark pairs from fitted cameras; averaged within design then over 12 designs", "chance 50%; pretrained VGGT 79.4% (v1), 74.2% (v2)"],
       ["Cross-view consistency (multi-view only)", "Do the depth maps of two views agree?", "warp view a's predicted depth into view b with the GT cameras, compare with the prediction there; median relative error and % of pixels within 2%", "GT depths themselves: about 98% within 2%"],
       ["Validation score (VGGT)", "Which snapshot to keep?", "mean synthetic validation error on the 20 validation objects", "lower is better"]],
      [1.25 * inch, 1.45 * inch, 2.6 * inch, 1.5 * inch], size=7.3)
H("5.1 Uncertainty", h2)
B(["<b>Paired bootstrap over 3-D models</b> (2,000 resamples): for an arm and a baseline, resample test models with replacement, recompute both means, and report the 95% interval "
   "of the difference. An interval that excludes zero is marked *. This captures test-set sampling noise, not run-to-run noise.",
   "<b>Seed noise</b>, measured once by training H1 twice with different seeds: about 1.0 ordering point, 2.0° of normals and 0.003 AbsRel on held-out DifferSketching. "
   "The two seeds differ by more than their bootstrap intervals, so bootstraps understate run-to-run variation. Differences below these sizes between single-seed arms "
   "are not established.",
   "<b>OpenSketch</b> has 12 designs; differences under 1 to 2 points are noise.",
   "<b>Backbone runs</b> use one seed each; the 500- and 10k-object tables have no seed replicate."])
H("5.2 Which numbers can be compared with which", h2)
P("Sections 1 and 2 of the VGGT results (the early suites) and all backbone runs are scored on the 210 G-Objaverse test objects with Informative Drawings or design-sketch "
  "input. The E/A/F/G/V/H/D series are scored on DifferSketching. These are different test sets with different difficulty: pretrained VGGT scores 79.5% ordering on "
  "Informative Drawings of G-Objaverse but 72.6% on DifferSketching. Compare within a table, not across tables, unless the text says the rows share a test set.")

# ----------------------------------------------------------------------------------------------------------------------
S.append(PageBreak())
H("6. VGGT results")
P("About forty fine-tuning runs, grouped by what they vary. Unless stated: VGGT-1B, aggregator and depth head trainable, learning rate 1e-6, one view per update, "
  "50,000 updates, final checkpoint, depth head, DifferSketching held-out ordering. Ordering in %, normals in degrees, AbsRel as a fraction (0.030 = 3.0%).")
H("6.1 Headline", h2)
table([["What", "Run", "Ordering", "Normal error", "AbsRel"],
       ["No fine-tuning", "pretrained", "72.6", "36.8", "0.035"],
       ["Baseline recipe", "E3", "78.7", "37.0", "0.037"],
       ["Best ordering", "D2", "<b>83.2</b>", "31.9", "0.036"],
       ["Best surface shape", "H8", "81.8", "<b>29.6</b>", "<b>0.029</b>"]], [1.6 * inch, 1.0 * inch, 1.2 * inch, 1.3 * inch, 1.2 * inch], size=8.5)
P("Fine-tuning adds about 6 points of ordering on real human sketches with the plainest recipe and about 10 with the best; the best shape run cuts normal error by 7°. "
  "On freehand OpenSketch view 1, however, no run scored on it beats pretrained (79.4%); the design-sketch arms stay within noise (E3 79.2) and the CAD2Sketch and mixed "
  "arms lose 4 to 9 points. Two readings are possible: OpenSketch is tiny and noisy, or the model trades a little of its photo-trained generality for sketch-specific "
  "accuracy. Both are reasons the main benchmark moved to DifferSketching.")

H("6.2 The early suites: head-only fine-tuning on 500 objects", h2)
P("The first experiments (sections 1 and 2 of the results file) trained only the depth or point head, at three learning rates, for 2,500 updates on 500 objects, with "
  "Informative Drawings input, scored on the 210 G-Objaverse test objects and OpenSketch.")
table([["Arm", "Head", "LR", "Ordering", "AbsRel %", "Normals", "OpenSketch"],
       ["RGB photo, pretrained (ceiling)", "depth", "-", "92.1", "3.18", "14.5", "-"],
       ["Canny edges, pretrained", "depth", "-", "74.6", "5.27", "27.6", "-"],
       ["Canny edges, fine-tuned", "depth", "1e-5", "76.8", "5.09", "30.2", "79.9"],
       ["Informative, pretrained", "depth", "-", "79.5", "4.69", "<b>25.1</b>", "79.3"],
       ["Informative, fine-tuned", "depth", "1e-5", "<b>81.6</b>", "<b>4.46</b>", "28.0", "79.3"],
       ["Informative, fine-tuned", "depth", "5e-5", "79.7", "4.66", "29.6", "79.1"],
       ["Informative, fine-tuned", "depth", "1e-4", "80.6", "4.58", "31.1", "79.4"],
       ["Informative, pretrained", "point", "-", "79.4", "4.76", "24.2", "77.8"],
       ["Informative, fine-tuned", "point", "1e-5", "80.7", "4.59", "24.6", "78.9"],
       ["Recipe: no confidence term", "depth", "1e-5", "81.8", "4.39", "25.3", "78.5"],
       ["Recipe: LR schedule", "depth", "1e-5", "81.2", "4.47", "27.4", "79.3"]],
      [1.9 * inch, 0.6 * inch, 0.55 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch], size=7.8)
B(["Sketches cost VGGT about 13 ordering points and 10° of normals relative to photos, before any training. Informative Drawings are easier than Canny edges.",
   "The lowest learning rate wins; higher rates hurt normals. Head-only fine-tuning buys 1 to 2 points in-domain, makes normals worse, and does not move OpenSketch at all.",
   "Dropping the confidence term in the loss removes most of the normal penalty (28.0° to 25.3°) at equal ordering.",
   "These two findings (head-only is not enough; be gentle) led to the current recipe: whole aggregator at 1e-6."])

H("6.3 E series: which training data", h2)
P("All 50,000 updates. E3 is the baseline that most later runs modify.")
table([["ID", "What it is", "Ordering", "Normals", "AbsRel", "OpenSketch v1 / v2"],
       ["E1", "CAD2Sketch release drawings only (1,990 designs)", "74.5", "39.8", "0.050", "70.0 / 65.0 (contaminated)"],
       ["E2", "E1 + mask head", "74.5", "39.7", "0.056", "65.5 / 61.3"],
       ["E3", "<b>Baseline.</b> 10,000 G-Objaverse objects, 4 neighbouring views, design sketches", "78.7", "37.0", "0.037", "79.2 / 73.4"],
       ["E4", "E3 + mask head", "79.0", "36.5", "0.047", "78.2 / 72.8"],
       ["E5", "ABO, 6,088 objects, design sketches", "79.0", "32.8", "0.037", "77.8 / 74.6"],
       ["E6", "E5 + mask head", "80.2", "33.4", "0.046", "76.8 / 74.5"],
       ["E7", "G-Objaverse + CAD2Sketch + ABO, mixed by object count", "81.6", "33.0", "0.037", "75.1 / 71.8"],
       ["E8", "E7 + mask head", "80.6", "34.0", "0.046", "73.6 / 71.0"],
       ["E9", "The three sources, equal weight per source", "<b>82.0</b>", "33.0", "0.036", "74.5 / 71.8"],
       ["E11", "E3's objects with 12 views spread around each object", "80.4", "33.5", "0.033", "-"],
       ["E12", "20,000 G-Objaverse objects, 4 neighbouring views", "79.8", "34.0", "0.036", "-"]],
      [0.4 * inch, 3.0 * inch, 0.7 * inch, 0.7 * inch, 0.65 * inch, 1.35 * inch], size=7.6)
B(["<b>Source variety is the biggest single lever:</b> E3 to E9 is +3.3 ordering points and 4° of normals.",
   "<b>CAD2Sketch alone is poor</b> (74.5): few objects, three views, and a very different drawing distribution. As one third of a mix it helps.",
   "<b>ABO alone beats G-Objaverse alone on shape</b> (32.8° vs 37.0°): its cameras are spread 90° apart with elevation variety, G-Objaverse's sit in a 45° wedge.",
   "<b>The mask head never helps the depth head</b> and raises AbsRel by about 0.01 in every pair; it was dropped from later recipes.",
   "<b>Doubling objects gives about one point</b> (E12 vs E3, +1.15 held-out, significant); 12 spread views give +1.75 (E11). Both are small next to variety."])

H("6.4 A series: extra losses and heads", h2)
P("E3's recipe plus one term, 20,000 updates, so the comparison point is E3 at 20,000 updates (about 81.1% ordering on the selection split, 31.2° normals), not E3's final row. "
  "Weights were set by gradient calibration so each term contributes about half the depth loss's gradient.")
table([["ID", "Term", "Definition", "Weight", "Ordering", "Normals", "AbsRel"],
       ["A1", "multi-scale depth-normal", "1 - cosine between normals of predicted and true depth at pixel steps 1, 2, 4; pixels across depth jumps > 5% skipped", "0.35", "80.9", "<b>31.7</b>", "0.035"],
       ["A2", "virtual normal (Yin et al., 2019)", "normals of planes through 8,192 random point triplets, prediction vs truth", "0.2", "79.5", "35.6", "0.038"],
       ["A3", "ranking", "8,192 pixel pairs with true gap at least 1%, soft-margin penalty on misordered pairs; mirrors the metric", "3.5", "81.0", "33.1", "0.034"],
       ["A4", "camera head", "VGGT's official camera loss; camera_head.* also trains", "12", "<b>81.4</b>", "32.8", "0.035"],
       ["A5", "point head", "joint depth + point training; point_head.* also trains", "official", "80.7", "33.5", "0.036"]],
      [0.4 * inch, 1.15 * inch, 2.55 * inch, 0.55 * inch, 0.7 * inch, 0.7 * inch, 0.65 * inch], size=7.5)
P("Only A1 is a significant improvement (normals -1.2° in the paired bootstrap, ordering unchanged); A4's +0.4 ordering is inside seed noise; A2 hurts. The ranking loss, "
  "which optimises the metric directly, does nothing beyond the base loss. Conclusion: at this scale the objective is not the bottleneck. Calibration also revealed that the "
  "hand-picked smoke-test weights would have made the normal terms 1.5 to 2.4x the depth gradient and the camera term 0.04x, which is why calibration replaced them.")

H("6.5 F series: field of view", h2)
P("Meshes re-rendered by us at a fixed 39.6° FOV versus FOV varied from 15 to 55° per view; 20,000 updates; compare F1 with F2 and F3 with F4.")
table([["ID", "What it is", "Ordering", "Normals", "AbsRel"],
       ["F1", "CAD meshes, fixed FOV", "78.2", "38.7", "0.046"],
       ["F2", "CAD meshes, varied FOV", "77.9", "35.8", "0.040"],
       ["F3", "G-Objaverse meshes, fixed FOV", "81.2", "32.4", "0.035"],
       ["F4", "G-Objaverse meshes, varied FOV", "80.9", "<b>30.2</b>", "<b>0.032</b>"]], [0.4 * inch, 3.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch], size=8)
P("Varied FOV improves surface shape by 2 to 3° of normals and lowers AbsRel in both pairs, at a small, non-significant cost in ordering. DifferSketching's fitted cameras "
  "sit at about 24°, which only the varied renders cover. This is the ordering-versus-shape trade that recurs in the H series.")

H("6.6 G series: drawing augmentation", h2)
table([["ID", "Augmentation", "Ordering", "Normals", "AbsRel"],
       ["G1", "re-draw the sketch every epoch", "79.4", "35.0", "0.036"],
       ["G2", "stroke perturbation", "79.9", "35.0", "0.035"],
       ["G3", "camera homography", "80.5", "34.2", "0.036"],
       ["G4", "style mix with Informative Drawings", "79.8", "34.5", "0.034"],
       ["G5", "hatching", "80.8", "34.2", "0.034"],
       ["G6", "all five together", "<b>82.0</b>", "33.7", "0.034"]], [0.4 * inch, 3.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch], size=8)
P("Each augmentation alone gives 1 to 2 points; all five together give +3.2, the same size as mixing sources. Hatching and the homography are the strongest singles.")

H("6.7 V series, E11, E12: more views and more objects", h2)
table([["ID", "Training views per object", "Ordering", "Normals", "AbsRel"],
       ["E3", "4 neighbouring views (0, 1, 2, 3), one side of the object", "78.7", "35.5 (sel)", "0.034 (sel)"],
       ["V2", "2 views on opposite sides (0 and 12)", "79.4", "32.4 (sel)", "0.030 (sel)"],
       ["V5", "5 spread views", "79.9", "34.8", "0.035"],
       ["V20", "20 spread views", "78.8", "35.4", "0.037"],
       ["E11", "12 spread views", "80.4", "33.5", "0.033"],
       ["E12", "20,000 objects, 4 neighbouring views", "79.8", "34.0", "0.036"]], [0.4 * inch, 3.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch], size=8)
P("<b>Key finding: views spread around the object beat the same number bunched on one side.</b> V2, with half as many drawings as E3 but from opposite sides, matches "
  "E3's ordering and improves normals by 2.75° (significant, paired bootstrap). Beyond that, more views bring nothing: V20 is no better than V5, and E11's 12 views give "
  "+1.75. Every E run peaks at 10,000 to 30,000 updates (2 to 3 passes over its data) and then declines, which the frozen drawings and the 45° wedge explain: each "
  "object offers only four distinct images.")

H("6.8 H series: combined recipes, and D2: a label-free line loss", h2)
P("\"Four augmentations\" = re-draw, strokes (p 0.7), homography (p 0.7), hatching (p 0.4). H1 and H1s2 differ only in the seed and give the noise yardstick.")
table([["ID", "Recipe", "Ordering sel", "Ordering held-out", "Normals sel / held-out", "AbsRel sel / held-out"],
       ["H1", "E9's three-source mix + four augmentations", "80.7", "82.4", "30.4 / 32.1", "0.032 / 0.035"],
       ["H1s2", "H1 with a second seed", "80.0", "81.4", "32.5 / 34.1", "0.033 / 0.038"],
       ["H2", "E11's 12-view data + four augmentations", "80.7", "81.8", "32.3 / 33.7", "0.031 / 0.034"],
       ["H3", "Mix using the 12-view G-Objaverse set + four augmentations", "80.9", "82.4", "30.8 / 31.8", "0.034 / 0.037"],
       ["H5", "F4's varied-FOV G-Objaverse + four augmentations", "80.9", "80.9", "<b>27.7</b> / 29.7", "<b>0.026</b> / 0.031"],
       ["H6", "H1 + outline gaps and stray strokes", "80.9", "82.1", "30.7 / 32.2", "0.032 / 0.035"],
       ["H7", "H1 + darker ink and fewer construction lines", "80.0", "81.9", "30.8 / 31.6", "0.032 / 0.035"],
       ["D2", "H1 + label-free line-consistency loss (weight 1.3)", "<b>82.0</b>", "<b>83.2</b>", "30.2 / 31.9", "0.032 / 0.036"],
       ["H8", "Three sources all re-rendered at FOV 15 to 55° + four augmentations + line loss", "80.6", "81.8", "28.1 / <b>29.6</b>", "0.026 / <b>0.029</b>"]],
      [0.45 * inch, 2.75 * inch, 0.7 * inch, 0.8 * inch, 1.1 * inch, 1.1 * inch], size=7.4)
P("<b>The line-consistency loss (D2).</b> Lines implied by the predicted depth (depth jumps above 3%, creases above 35°, extracted differentiably as soft lines) should lie "
  "on the ink of the input sketch. The loss multiplies each predicted line's strength by its distance to the nearest ink pixel, so a line drawn where nothing is inked is "
  "penalised. It uses only the input image and the intrinsics, never the depth label, which is why it is called label-free. Its gradient is nearly orthogonal to the depth "
  "loss's (cosine 0.04), and the D1 diagnostic (below) predicted little from it. Yet D2 has the best ordering on both splits: +1.3 over H1 on selection (significant), "
  "+0.8 on held-out (interval touches zero), and +1.8 to +2.1 over the weaker H1 seed. The gain is the same size as the seed gap, so a second D2 seed is running before it is called an effect.")
P("<b>H8</b> combines everything that helped shape: varied FOV on all three sources, the augmentations and the line loss. It has the best surface shape of any run, "
  "normals 2.5 to 4.5° and AbsRel 0.006 to 0.009 better than both H1 seeds, with ordering at H1's level. But D2's ordering gain did not carry over: H8 is 1.3 to 1.4 "
  "points below D2 on both splits. Either varied FOV costs ordering, as F2 vs F1 and F4 vs F3 hinted, or D2's gain was partly seed luck. H9 (H8 without the line loss) is "
  "running to separate these. <b>H6 and H7</b>, the two appearance fixes suggested by the drawing analysis, are indistinguishable from H1: matching pen darkness, "
  "thinning construction lines or adding novice-style gaps did not improve transfer.")
fig(OUT / "project-vggt-curves.png", W, "Training loss and validation score for the poster runs. H5 and H8, the varied-FOV runs, have a different validation set, so their validation curves sit on a different scale. Every run keeps improving slowly over 50k updates on the synthetic validation, while DifferSketching ordering peaks earlier.")

H("6.9 Analyses without training", h2)
P("<b>Where the novice gap comes from.</b> Every arm scores about 3.5 ordering points lower on novice sketches than on professional ones, and no recipe closed it. Per-sketch cue "
  "coverage against the true geometry (G6, all 125 models) shows novices cover 84.8% of the true outline versus 92.7% for professionals, cover fewer creases (81% vs 86%), "
  "and put 5.7% of their ink off the object versus 2.5%, while using the same total ink. In a linear model, controlling for coverage shrinks the professional advantage from "
  "+3.1 to +1.2 points. So the gap is mostly missing and stray lines, not style. H6 targeted exactly this and did not help, which suggests the training drawings' own "
  "off-object ink (next paragraph) already covers that case.")
table([["Measure", "DS novice", "DS professional", "OpenSketch", "G-Objaverse design sketch", "ABO design sketch", "CAD2Sketch", "Informative Drawings"],
       ["Ink grey level (0 = black)", "41", "41", "157", "146", "147", "159", "152"],
       ["Ink off the object, % of ink", "5.5", "2.8", "-", "25.4", "18.0", "1.9", "0.0"],
       ["Drawing size, % of image side", "77", "76", "76", "99.8", "99.8", "77", "72"],
       ["Field of view, °", "24.1", "23.9", "-", "39.6", "39.6", "45.0", "39.6"],
       ["True outline with ink within 3 px, %", "87", "94", "-", "100", "100", "97", "100"],
       ["Stroke width, px", "3.7", "3.8", "1.5", "3.0", "3.0", "2.4", "2.2"]],
      [1.5 * inch, 0.6 * inch, 0.8 * inch, 0.7 * inch, 0.95 * inch, 0.7 * inch, 0.7 * inch, 0.85 * inch], size=7)
P("<b>Train versus test drawings.</b> The table measures the domain shift. DifferSketching's registered strokes are near-black while every training source is light pencil; "
  "the design sketches put 18 to 25% of their ink off the object as scaffold and guide lines, DifferSketching has none and OpenSketch has them; training objects fill the "
  "frame while test objects fill 77% of it; and the test field of view is 24° against 39.6° in training. Of these, only FOV (H5, H8) has moved results; darkness and "
  "construction lines (H7) and outline gaps (H6) did not.")
P("<b>D1: does line agreement track depth quality?</b> Lines extracted from predicted depth were compared with the sketch's ink on the 1,030 selection sketches. Across "
  "models the overlap F1 moves with depth quality (pretrained 0.21, H2 0.43, ground truth 0.75), but across sketches it does not (Spearman |rho| at most 0.23 with mixed "
  "signs). Matching lines is necessary but far from sufficient, which makes D2's gain surprising and worth a second seed.")
P("<b>Diffusion re-draw pilot.</b> 200 design sketches were redrawn by Stable Diffusion 1.5 with ControlNet to look like beginner pencil sketches. Line-art conditioning at "
  "strength 0.7 keeps 98% of the true feature lines and adds about 18% new ink; scribble conditioning invents geometry (over half its ink is not in the source). Usable but "
  "it reproduces the construction lines it is given and outputs light pencil, so it does not close the measured gaps. On hold.")

# ----------------------------------------------------------------------------------------------------------------------
H("7. Conventional-backbone baselines")
P("The backbone work answers Q3 with the models of section 2.2. Two experiments: the original one-day comparison on 500 objects with Informative Drawings, and a rerun on "
  "the teammates' 10,000-object design-sketch set, the same data the VGGT baseline E3 trains on.")
H("7.1 500 objects, Informative Drawings, 630 updates", h2)
table([["Model", "Trainable params", "Ordering before", "Ordering after", "AbsRel after %", "Normals after", "OpenSketch before", "OpenSketch after"],
       ["VGG-16, ImageNet", "15.2 M", "52.6", "63.7", "6.40", "38.5", "50.7", "61.7"],
       ["VGG-16, random init", "15.2 M", "52.4", "58.8", "6.52", "38.1", "50.2", "53.3"],
       ["ResNet-50, ImageNet", "24.4 M", "51.9", "64.6", "6.71", "38.7", "48.5", "53.2"],
       ["DINOv2 ViT-S/14 frozen + decoder", "0.49 M", "52.4", "<b>70.0</b>", "<b>5.80</b>", "38.0", "45.1", "<b>70.9</b>"],
       ["flat plane", "0", "0", "0", "6.62", "-", "-", "-"],
       ["VGGT pretrained, same input (reference)", "0", "-", "79.5", "4.69", "25.1", "-", "79.3"]],
      [1.9 * inch, 0.75 * inch, 0.7 * inch, 0.7 * inch, 0.75 * inch, 0.7 * inch, 0.8 * inch, 0.75 * inch], size=7.3)
fig(OUT.parent / "backbones" / "before-after.png", W * 0.9, "Before (untrained decoder, step 0) and after training, 500 objects. All four start at chance; every point comes from the sketch training.")
B(["<b>Pretraining matters</b>: the VGG pair, identical in everything but initial weights, differs by 4.9 ordering points in-domain and 8.5 on OpenSketch. With 500 objects a 15 M-parameter network cannot learn good low-level features on its own.",
   "<b>Architecture alone does not</b>: ResNet-50 ties VGG-16 in-domain and is much worse on OpenSketch, where it looks like the random-init VGG. Its 1/32 output grid hurts fine depth.",
   "<b>The kind of pretraining matters most</b>: self-supervised DINOv2 features, frozen, beat two fully fine-tuned ImageNet classifiers by 5 to 6 points and transfer to human drawings far better (70.9 vs 61.7). This mirrors VGGT, which starts from a DINOv2 encoder.",
   "<b>Normals are flat across models</b> (38°): the small decoder gets the coarse front/back layout and misses fine relief, as the qualitative grid shows.",
   "<b>The gap to VGGT is large</b>: about 10 ordering points and 13° of normals separate the best backbone from untouched VGGT on the same input, with the caveat of a different training budget."])
fig(OUT.parent / "backbones" / "qualitative-grid.png", W * 0.58, "Six test objects: sketch, true depth, and the four models' predictions after median alignment, 500-object runs.")

H("7.2 10,000 objects, design sketches, 6,250 updates", h2)
P("Same four models and decoder, retrained on shape-adaptation-10k-v1-design-sketch (10,000 training objects, the procedural design sketches of section 3.2, the same "
  "drawing cache E3 uses), 5 epochs with one view per object per epoch, scored on the same 210 test objects drawn in the same style. This is a separate experiment, not a "
  "rerun: both the training set and the sketch style change. The 500-object numbers are in parentheses.")
table([["Model", "Trainable params", "Val AbsRel %", "Ordering", "AbsRel %", "Normals", "OpenSketch"],
       ["ResNet-50, ImageNet", "24.4 M", "<b>4.33</b>", "<b>77.1</b> (64.6)", "<b>5.16</b> (6.71)", "<b>30.8</b> (38.7)", "69.4 (53.2)"],
       ["DINOv2 ViT-S/14 frozen + decoder", "0.49 M", "4.71", "73.9 (70.0)", "5.41 (5.80)", "34.3 (38.0)", "<b>71.5</b> (70.9)"],
       ["VGG-16, ImageNet", "15.2 M", "5.01", "72.9 (63.7)", "5.63 (6.40)", "35.9 (38.5)", "68.8 (61.7)"],
       ["VGG-16, random init", "15.2 M", "5.41", "68.5 (58.8)", "5.93 (6.52)", "36.8 (38.1)", "66.6 (53.3)"],
       ["flat plane", "0", "-", "0", "6.62", "-", "-"]],
      [2.0 * inch, 0.85 * inch, 0.8 * inch, 1.0 * inch, 0.95 * inch, 0.95 * inch, 0.9 * inch], size=7.5)
B(["<b>With 20x more objects the fully fine-tuned CNNs gain 9 to 12 ordering points and ResNet-50 becomes the best in-domain model</b>, improving every epoch and not yet plateaued at 5 epochs. It ends 2.4 points under pretrained VGGT on Informative Drawings, a different input, so indicative only.",
   "<b>The frozen DINOv2 decoder gains only 4 points</b>: with 0.49 M adaptable parameters it cannot absorb the extra data. It is still the best on real OpenSketch drawings (71.5%). Its advantage is transfer, not fitting.",
   "<b>Pretraining still matters but less</b>: the ImageNet-vs-random VGG gap shrinks from 4.8 to 4.4 points in-domain and from 8.5 to 2.2 on OpenSketch. More data partly substitutes for ImageNet features.",
   "<b>Normals finally move</b> (ResNet-50 30.8°), which the 500-object runs never did: fine relief needs data, not just a pretrained start.",
   "OpenSketch rises for every model even though the training style changed from contours to design sketches, so the scaffold and guide lines did not confuse transfer to designer drawings, which contain such lines too."])
fig(OUT.parent / "backbones-10k" / "learning-curves.png", W * 0.8, "10k runs: training loss (smoothed) and validation AbsRel per epoch.")
fig(OUT.parent / "backbones-10k" / "qualitative-grid.png", W * 0.58, "Six test objects, 10k runs: design sketch, true depth, four predictions after median alignment.")
H("7.3 What the backbone experiments say about VGGT", h2)
P("VGGT's advantage over a small network is real but it has two separable parts. One part is the DINOv2-style self-supervised features, which a frozen 22 M encoder "
  "already provides and which transfer best to human drawings. The other is the ability to fit fine geometry, which VGGT has from its 3-D pretraining and which a CNN "
  "can only approach with ten thousand objects. The remaining gap at 10k objects (77.1 vs 79.5 pretrained, 81.6 to 83 fine-tuned) is what a billion parameters of "
  "geometry pretraining buys. A fully controlled comparison (same data, same test set, DifferSketching scoring for the backbones) is listed as future work by the teammates "
  "and is now straightforward, since the 10k models exist.")

# ----------------------------------------------------------------------------------------------------------------------
H("8. Multi-view fusion")
P("Q4 was studied with the module of section 2.3 on the 500-object Informative Drawings data. Inputs: 1, 2 or 4 sketches of the same test object from different cameras "
  "(views 00000, 00003, 00001, 00002). <i>Independent</i> = the trained single-view model run on each view separately; <i>fused</i> = MultiViewDepthNet. View-0 columns are "
  "directly comparable with the single-view tables.")
table([["Model", "Mode", "Views", "Ordering view 0", "Ordering mean over views", "AbsRel view 0 %", "Consistency shared / per-view (% within 2%)"],
       ["DINOv2 frozen", "independent", "1 / 2 / 4", "70.0 / 70.0 / 70.0", "70.0 / 73.2 / 74.4", "5.80", "54 / 64 at 4 views"],
       ["DINOv2 + fusion", "fused", "1 / 2 / 4", "71.2 / <b>72.3</b> / 72.3", "71.2 / 74.6 / <b>77.0</b>", "5.6", "56 / 67 at 4 views"],
       ["VGG-16 ImageNet", "independent", "1 / 2 / 4", "63.7 / 63.7 / 63.7", "63.7 / 66.5 / 67.7", "6.40", "53 / 64 at 4 views"],
       ["VGG-16 + fusion", "fused", "1 / 2 / 4", "64.9 / 65.9 / 66.0", "64.9 / 68.0 / 70.0", "6.2", "53 / 64 at 4 views"],
       ["GT depth (ceiling for consistency)", "-", "-", "-", "-", "-", "98"]],
      [1.3 * inch, 0.8 * inch, 0.6 * inch, 1.05 * inch, 1.15 * inch, 0.75 * inch, 1.15 * inch], size=7.3)
fig(OUT.parent / "multiview" / "multiview.png", W, "Independent single-view models (dashed) versus fused models (solid) as the number of input sketches grows; right, cross-view consistency.")
P("<b>Does the fusion use the other view?</b> An ablation re-scores view 0 with the second input replaced. Fused DINOv2: real pair 72.3%, view 0 alone 71.2, a wrong object's "
  "sketch 70.9, a copy of view 0 71.2, a blank image 71.6; fused VGG-16: 65.9 / 64.9 / 64.8 / 64.9 / 64.2. The real second view is the best input and a wrong object hurts, so "
  "the fusion reads the other view, but its learned reliance is about one point. The small gain is a property of the trained model, not an evaluation artefact.")
P("<b>Why the gain is small, and why that is not a bug.</b> The model receives no cameras, so it must infer correspondence from two line drawings 15° apart, which is hard even "
  "for VGGT (whose own cross-view reprojection error on sketches is about 64 px). The rise of the mean-over-views column with 4 views comes mostly from the later views being "
  "easier cameras, not from fusion. On the VGGT side the same pattern appears: a second synthetic view lifts ordering from about 82 to 89, but OpenSketch does not move, and "
  "every current VGGT training arm uses one view per update. Combining views remains VGGT's main untested strength on this task (section 10).")

H("8.2 Fusion at 10,000 objects (December 14)", h2)
P("The same two fused models were retrained on the 10k design-sketch set on an AWS L40S: 4 epochs of interleaved 1-view and 2-view batches, 15,000 updates each "
  "(about 27 minutes for DINOv2, 31 for VGG-16), selection on view-0 AbsRel under 2-view input. The independent rows are the 10k single-view models of section 7.2 "
  "re-scored with 2 and 4 views. Everything below is additional to the 500-object table above; nothing there was replaced.")
table([["Model", "Mode", "Trainable params", "Ordering view 0: 1 / 2 / 4 views", "Ordering mean over views: 1 / 2 / 4", "AbsRel view 0, 2 views", "Consistency shared, % within 2%: 2 / 4 views"],
       ["DINOv2 frozen + fusion", "fused", "3.7 M", "79.0 / 81.2 / 81.1", "79.0 / 83.1 / 84.0", "4.50", "68 / 74"],
       ["VGG-16 ImageNet + fusion", "fused", "18.5 M", "79.9 / <b>82.1</b> / 81.9", "79.9 / 84.7 / <b>85.4</b>", "<b>4.29</b>", "71 / <b>78</b>"],
       ["DINOv2 frozen", "independent", "0.49 M", "73.9 / 73.9 / 73.9", "73.9 / 77.3 / 79.0", "5.41", "56 / 61"],
       ["ResNet-50 ImageNet", "independent", "24.4 M", "76.8 / 76.8 / 76.8", "76.8 / 79.4 / 80.6", "5.18", "57 / 62"],
       ["VGG-16 ImageNet", "independent", "15.2 M", "72.8 / 72.8 / 72.8", "72.8 / 75.6 / 77.4", "5.63", "54 / 60"],
       ["VGG-16 random", "independent", "15.2 M", "68.5 / 68.5 / 68.5", "68.5 / 71.4 / 73.2", "5.93", "54 / 62"]],
      [1.35 * inch, 0.75 * inch, 0.65 * inch, 1.25 * inch, 1.3 * inch, 0.75 * inch, 1.1 * inch], size=7.2)
fig(OUT.parent / "multiview-10k" / "multiview.png", W, "10k runs: independent (dashed) versus fused (solid) as input views grow; right, cross-view consistency. Compare with the 500-object figure above.")
B(["<b>A second view is now worth about 2 ordering points on view 0</b> (79.0 to 81.2; 79.9 to 82.1), twice the 500-object gain, and cross-view consistency rises from the "
   "mid-50s to the 70s, so the attention is matching views rather than averaging. A fourth view adds nothing on view 0 but lifts the mean over views further, "
   "as in VGGT's own behaviour with longer sequences.",
   "<b>VGG-16 + fusion at 82.1% with two sketches is the best backbone number in the project</b> and sits above pretrained VGGT's single-sketch 79.5% on Informative "
   "Drawings, with the usual caveat that the inputs differ.",
   "<b>The 1-view fused rows are not a fusion result.</b> They are 5 to 7 points above the single-view models, but the fused models saw 15,000 updates against 6,250 and carry "
   "3.3 M extra attention parameters, so that gap is budget and capacity. The honest fusion effect is the 1-view to 2-view step inside each fused row.",
   "<b>The fusion now depends on the second view.</b> Re-scoring view 0 with the second input replaced (same ablation as the 500-object run, <i>output/multiview-10k/second-view-ablation.json</i>): DINOv2 + fusion scores 81.2% with the real pair, 79.0 with view 0 alone, 79.0 with a copy of view 0, 78.7 with a blank, and <b>70.9 with a wrong object's sketch</b>; VGG-16 + fusion 82.1 / 79.9 / 79.9 / 79.2 / <b>70.3</b>. At 500 objects a wrong object cost 0.3 points; at 10k it costs 8 to 10, and a copy or a blank is harmless. The model has learned to trust the second view as evidence about the same object, which is what a multi-view model should do, and it is the clearest sign in the project that the fusion extrapolates beyond averaging."])
# ----------------------------------------------------------------------------------------------------------------------
H("9. Compute and engineering")
table([["Machine", "GPU", "Speed", "Ran"],
       ["Adroit (Princeton Research Computing, Slurm)", "A100 80 GB or A40", "~0.38 s/update", "E1, E2, E4, E5, pretrained evaluations"],
       ["ionic (Princeton CS cluster, Slurm)", "RTX A6000 48 GB", "~0.7 s/update", "A1, A2, A4, A5, F1, F2, E6, E7"],
       ["AWS, two g6e.2xlarge instances", "NVIDIA L40S 48 GB", "~0.6 to 0.8 s/update", "E3, E9, A3, E8, E11, later H/D arms; Blender re-renders"],
       ["Modal (serverless)", "A100 80 GB", "~0.5 s/update", "F3, F4"],
       ["Apple-silicon Macs (MPS)", "-", "~22 min per snapshot score; 0.4 to 1.0 s/update for the backbones", "scoring every VGGT snapshot, data preparation, all backbone and multi-view runs"]],
      [2.0 * inch, 1.2 * inch, 1.5 * inch, 2.1 * inch], size=7.5)
B(["Every VGGT update is a full forward and backward pass of a 1.2 B-parameter model; a 50k-update arm is 6 to 12 GPU-hours, and about forty arms were run across five compute sources, with a watcher that cancels duplicate copies of an arm queued on several machines.",
   "Everything is resumable and cached: re-running an arm continues from its last checkpoint, and every scoring stage skips if its result file exists.",
   "Reproducibility: pinned VGGT commit; SHA-256 of every data file folded into a dataset hash recorded in each run; frozen weights verified bit-identical after training; seeds for every random choice (views, drawings, augmentations, metric pixel pairs); configs in git; W&B logs.",
   "The backbone and multi-view code is additive to the repository: new modules, scripts, configs and 24 tests; the VGGT training path was not modified. The 10k backbone runs (about 6 hours on a Mac) were made possible by copying the teammates' 10k dataset and drawing cache from the AWS box while its GPU was busy."])

# ----------------------------------------------------------------------------------------------------------------------
H("10. Caveats, open questions and what comes next")
H("10.1 Caveats", h2)
B(["<b>One seed per arm.</b> Seed noise is about 1 ordering point and 2° of normals. Several of the differences discussed (D2 over H1, H3 vs H1, A4) are that size.",
   "<b>Different test sets.</b> Early suites and backbones are scored on G-Objaverse test objects; the main series on DifferSketching. Never compare across.",
   "<b>Oracle scale.</b> Every depth metric aligns to ground truth by the median. Nothing here measures metric size.",
   "<b>Development test set.</b> The 210 G-Objaverse test objects were inspected during the project; DifferSketching's held-out split is the only truly blind set.",
   "<b>Contamination.</b> CAD2Sketch's OpenSketch scores are contaminated by borrowed strokes; the opensketch_style sketch generator was avoided for the same reason.",
   "<b>OpenSketch is tiny.</b> 12 designs; the finding that no run beats pretrained there is real but weakly powered.",
   "<b>The backbone-vs-VGGT comparison is not controlled</b>: different budgets, and at 10k a different sketch style from VGGT's Informative Drawings reference."])
H("10.2 What the evidence says, in order of confidence", h2)
B(["Fine-tuning the whole aggregator at a tiny rate on synthetic sketches improves human-sketch ordering by 6 to 10 points. (Many runs, two seeds, bootstraps.)",
   "Variety of training data beats volume: sources, augmentations, FOV, view spread. (Several independent pairs.)",
   "Extra losses and heads change little; the mask head hurts AbsRel. (Five arms, calibrated weights.)",
   "Varied FOV buys shape and costs a little ordering; no run is best on both. (F pairs, H5, H8.)",
   "Self-supervised features transfer best to human drawings; fine-tuned CNNs catch up in-domain with enough objects. (Backbone tables at 500 and 10k.)",
   "The line-consistency loss may be the best ordering lever found. (One seed; second seed running.)"])
H("10.3 Next steps the team has listed", h2)
B(["Second seeds for D2 (running), and H9 = H8 without the line loss, to settle whether the loss or seed luck explains D2.",
   "Multi-view training of VGGT on the new data (views: mixed), scored single-view, to check that pair training does not cost single-sketch accuracy; a multi-view human benchmark would be needed to measure the upside.",
   "More objects and more spread views together (20k x 12 views), now justified since each helped alone.",
   "A controlled backbone comparison: the 10k backbone models scored on DifferSketching, and larger DINOv2 variants (B, L) frozen and unfrozen.",
   "Combine A1's normal loss with the best data recipe. Decide which benchmark sets the stopping rule, since DifferSketching peaks at 20 to 30k updates while OpenSketch keeps improving to 50k."])

# ----------------------------------------------------------------------------------------------------------------------
H("11. Glossary")
table([["Term", "Meaning"],
       ["Aggregator", "VGGT's stack of 24 alternating frame/global attention blocks; the part that is fine-tuned."],
       ["Alternating attention", "Attention within one image (frame) alternated with attention across all images (global)."],
       ["AbsRel", "Mean absolute relative depth error after median scale alignment."],
       ["Arm", "One training configuration in an experiment series, e.g. E3, H8."],
       ["Design sketch", "Our procedural line drawing: feature lines plus bounding-box scaffold and guide lines, pen-styled, with no human strokes."],
       ["DifferSketching", "Human-sketch benchmark with registered strokes and fitted cameras; selection (42 models) and held-out (83 models) splits."],
       ["DPT head", "Dense Prediction Transformer decoder that turns transformer tokens into a per-pixel map."],
       ["Drawing cache", "The frozen set of drawings for a dataset version, one per view, referenced from version.json."],
       ["Field of view (FOV)", "The camera's angular width; fixed 39.6° in G-Objaverse, 15 to 55° in the re-renders, about 24° in human sketches."],
       ["G-Objaverse", "Objaverse objects rendered with G-buffers (depth, normals, masks) by the GObjaverse project; our main 3-D source."],
       ["Gradient calibration", "Setting a loss term's weight so its gradient is a fixed fraction of the base loss's gradient."],
       ["Held-out split", "Test data used once for final reporting; never used to choose anything."],
       ["Homography", "A 3 x 3 image warp; here the warp induced by rotating the camera about its centre."],
       ["Informative Drawings", "A GAN that turns photos into line drawings; contour_style checkpoint used."],
       ["Mask head", "A small added head predicting object vs background from aggregator tokens."],
       ["Median alignment", "Scaling the predicted depth so its median matches the true median inside the mask."],
       ["MPS", "Apple's Metal GPU backend for PyTorch, used for the Mac runs."],
       ["OpenSketch", "105 designer drawings of 12 products with sparse 3-D landmarks; scored by landmark depth ordering."],
       ["Ordering (depth-order accuracy)", "Share of pixel pairs whose predicted depth order is correct; chance 50%."],
       ["Paired bootstrap", "Resampling test models to get an interval for the difference between two arms."],
       ["Reference view", "View 0; the frame whose camera defines the coordinate system and whose metrics are reported."],
       ["Selection split", "Test data allowed to choose checkpoints; separate from held-out."],
       ["Snapshot", "A weights-only checkpoint written every 10,000 updates."],
       ["VGGT", "Visual Geometry Grounded Transformer (Wang et al., CVPR 2025), the 1.2 B-parameter model being fine-tuned."]],
      [1.6 * inch, W - 1.6 * inch], size=7.8)

# ----------------------------------------------------------------------------------------------------------------------
S.append(PageBreak())
H("Appendix A. Every experiment ID")
P("VGGT arms unless marked. Scores: DifferSketching held-out ordering %, normal error °, AbsRel (fraction), final checkpoint, depth head. Early suites and backbones are "
  "on G-Objaverse test objects and are in sections 6.2 and 7.")
table([["ID", "What it is", "Updates", "Ordering", "Normals", "AbsRel"],
       ["pretrained", "VGGT-1B, no fine-tuning", "0", "72.6", "36.8", "0.035"],
       ["E1", "CAD2Sketch release drawings only", "50k", "74.5", "39.8", "0.050"],
       ["E2", "E1 + mask head", "50k", "74.5", "39.7", "0.056"],
       ["E3", "Baseline: 10k G-Objaverse, 4 neighbouring views, design sketches", "50k", "78.7", "37.0", "0.037"],
       ["E4", "E3 + mask head", "50k", "79.0", "36.5", "0.047"],
       ["E5", "ABO design sketches", "50k", "79.0", "32.8", "0.037"],
       ["E6", "E5 + mask head", "50k", "80.2", "33.4", "0.046"],
       ["E7", "Three sources mixed by object count", "50k", "81.6", "33.0", "0.037"],
       ["E8", "E7 + mask head", "50k", "80.6", "34.0", "0.046"],
       ["E9", "Three sources, equal weight", "50k", "82.0", "33.0", "0.036"],
       ["E11", "E3 objects, 12 spread views", "50k", "80.4", "33.5", "0.033"],
       ["E12", "20k G-Objaverse objects", "50k", "79.8", "34.0", "0.036"],
       ["V2 / V5 / V20", "E3 objects with 2 / 5 / 20 spread views", "50k", "79.4 / 79.9 / 78.8", "34.2 / 34.8 / 35.4", "0.033 / 0.035 / 0.037"],
       ["A1", "E3 + multi-scale depth-normal loss", "20k", "80.9", "31.7", "0.035"],
       ["A2", "E3 + virtual-normal loss", "20k", "79.5", "35.6", "0.038"],
       ["A3", "E3 + ranking loss", "20k", "81.0", "33.1", "0.034"],
       ["A4", "E3 + camera head trained", "20k", "81.4", "32.8", "0.035"],
       ["A5", "E3 + point head trained", "20k", "80.7", "33.5", "0.036"],
       ["F1 / F2", "CAD meshes re-rendered, fixed / varied FOV", "20k", "78.2 / 77.9", "38.7 / 35.8", "0.046 / 0.040"],
       ["F3 / F4", "G-Objaverse meshes re-rendered, fixed / varied FOV", "20k", "81.2 / 80.9", "32.4 / 30.2", "0.035 / 0.032"],
       ["G1 to G5", "E3 + re-draw / strokes / homography / style mix / hatching", "50k", "79.4 / 79.9 / 80.5 / 79.8 / 80.8", "35.0 / 35.0 / 34.2 / 34.5 / 34.2", "0.036 / 0.035 / 0.036 / 0.034 / 0.034"],
       ["G6", "E3 + all five augmentations", "50k", "82.0", "33.7", "0.034"],
       ["H1 / H1s2", "E9 mix + four augmentations, two seeds", "50k", "82.4 / 81.4", "32.1 / 34.1", "0.035 / 0.038"],
       ["H2", "E11 12-view data + four augmentations", "50k", "81.8", "33.7", "0.034"],
       ["H3", "Mix with 12-view G-Objaverse + four augmentations", "50k", "82.4", "31.8", "0.037"],
       ["H5", "F4 varied-FOV data + four augmentations", "50k", "80.9", "29.7", "0.031"],
       ["H6", "H1 + novice gaps and stray strokes", "50k", "82.1", "32.2", "0.035"],
       ["H7", "H1 + darker ink, fewer construction lines", "50k", "81.9", "31.6", "0.035"],
       ["H8", "Three sources at varied FOV + four augmentations + line loss", "50k", "81.8", "29.6", "0.029"],
       ["D1", "Diagnostic, no training: line agreement vs depth error", "-", "-", "-", "-"],
       ["D2", "H1 + line-consistency loss", "50k", "83.2", "31.9", "0.036"],
       ["D2s2, H9", "Second D2 seed; H8 without the line loss", "running", "-", "-", "-"],
       ["Backbones, 500", "VGG-16 IN / VGG-16 rand / ResNet-50 / DINOv2-S frozen, Informative Drawings (G-Objaverse test)", "630", "63.7 / 58.8 / 64.6 / 70.0", "38.5 / 38.1 / 38.7 / 38.0", "0.064 / 0.065 / 0.067 / 0.058"],
       ["Backbones, 10k", "Same four, design sketches (G-Objaverse test)", "6,250", "72.9 / 68.5 / 77.1 / 73.9", "35.9 / 36.8 / 30.8 / 34.3", "0.056 / 0.059 / 0.052 / 0.054"],
       ["Multi-view, 500", "VGG-16 + fusion / DINOv2 + fusion, view 0 with 2 views, Informative Drawings (G-Objaverse test)", "1,128", "65.9 / 72.3", "-", "-"],
       ["Multi-view, 10k", "VGG-16 + fusion / DINOv2 + fusion, view 0 with 1 / 2 / 4 views, design sketches (G-Objaverse test)", "15,000", "79.9 / 82.1 / 81.9 and 79.0 / 81.2 / 81.1", "-", "0.043 / 0.045 at 2 views"]],
      [0.9 * inch, 2.75 * inch, 0.55 * inch, 0.9 * inch, 0.85 * inch, 0.85 * inch], size=6.6)
P("Sources: EXPERIMENTS.md, results/advisor-tables-2026-12-11.md, results/sketchdata.md, docs/sketch-data-experiments.md and INDEX.md on branch worktree-fov-loss-ablations; "
  "output/backbones/, output/backbones-10k/, output/multiview/ and output/multiview-10k/ on branch backbone-baselines. Every number above was copied from those files on December 14, 2026.", small)

doc = SimpleDocTemplate(str(OUT / "project-report.pdf"), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="Depth from a single sketch: project report")
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print(OUT / "project-report.pdf")
