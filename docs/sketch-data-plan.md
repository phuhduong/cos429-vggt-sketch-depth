# Sketch training-data plan: masking, design-sketch drawing styles, new sources

Status: proposal, 2026-12-10. Follows the 37-arm Adroit suite (`output/adroit/summary.md`) and the
OpenSketch analysis (`output/opensketch-viz/`, `scripts/compare_opensketch_id.py`).

## 1. Why

Fine-tuning gets better on our own test set but not on real designer sketches (OpenSketch).

| Evidence | Numbers (210 G-Objaverse test objects / OpenSketch object macro, 1 view) |
|---|---|
| More objects help in-domain | depth head, 5 epochs: order +2.3 (500 objects) → +5.4 (10k) |
| …but not OpenSketch | same runs: OpenSketch +0.0 → −2.2; unfrozen backbone −2.9 (95% CI [−5.5, −0.5]) |
| The gap is mostly input appearance | re-drawing OpenSketch through Informative Drawings recovers about half to most of the drop: unfrozen backbone −3.0 → −1.1, 10k depth −2.3 → −0.4 vs pretrained |
| Style variety is the only thing that helped | 50% Canny mix: +0.2 original, +1.0 translated (within noise) |
| Background is unsupervised | the loss uses `point_masks` only (`sketch_depth/model.py:186,207`); fine-tuned models predict blotchy and often *near* background and a near ring just outside the object outline; edge landmarks read it through bilinear sampling |

Reading: the bottleneck is the **distribution of drawings**, not object count. Our training drawings
are clean outlines of visible edges. Designer concept sketches are built from things we never show:

- construction / scaffold lines (bounding boxes, axes, lines toward vanishing points, ellipses),
- see-through (hidden) outlines,
- overdrawn, overshooting, imprecise strokes with varying pressure,
- hatching and shading.

Goal: a training mix with a **wide variety** of these, while keeping depth labels exact.

## 2. Workstream A: masking the background (do first, applies to every later run)

1. **Background-farther loss.** Hinge on background pixels: `relu(max_object_depth + margin − pred)`,
   using the existing G-Objaverse masks. Small weight; depth/joint modes only.
2. **Mask channel.** One extra output channel on the depth head, binary cross-entropy against the true
   mask. Free labels for all 10k objects. Used at inference to blank the background.
3. **Inference / evaluation.**
   - Visualisation: blank or fade outside the mask.
   - OpenSketch: add a nearest-pixel or inward-shifted landmark sampler as a *secondary* metric, so
     outline bleed is measured separately from shape errors.
   - In-domain metrics stay masked as now.
4. **Mask from the drawing's ink** (find strokes → thicken → fill → keep largest region) as a
   no-training baseline. Score every mask method by overlap (IoU) with the true masks on the 210 test
   drawings.

## 3. Workstream B: design-sketch styles on G-Objaverse (no new download)

Yes: we should add construction lines and the rest to the G-Objaverse data we already have. It is the
cheapest way to change the drawing distribution, and the labels (depth, normals, camera) stay exact
because only the input image changes.

What each G-Objaverse view gives us: RGB, depth + normals (`_nd.exr`), exact camera, object mask.

| Effect | How to draw it from what we have | Fidelity |
|---|---|---|
| Visible feature lines | depth / normal discontinuities, silhouettes (cleaner than Canny) | exact |
| Bounding-box scaffold | object 3D box from the depth of all views, its 12 edges projected with the true camera, drawn faint and overshooting | exact geometry, generic |
| Perspective guide lines | world-axis vanishing points from the camera; extend detected straight feature lines toward them past their endpoints | good for boxy objects |
| Axes / ellipses | symmetry axis of the box; ellipses at circular cross-sections found from depth (fit circles on planar slices) | approximate, best on round objects |
| See-through outlines | fuse depth from the *other* views into a point cloud, take the parts hidden in this view, project their silhouette and crease lines, draw faint | approximate; needs more views (below) |
| Overdraw, overshoot, wobble, pressure | parametric stroke model: split lines into strokes, jitter endpoints and angles, repeat strokes 1–3×, extend past ends, vary opacity and width along the stroke | style only |
| Hatching / shading | hatch along normal-derived directions in darker regions | style only |

Notes:

- We currently fetch 4 views per object. See-through outlines need more views of the back of the
  object: G-Objaverse provides more `campos_512_v4` views per object (count to confirm), at about
  0.25 MB each. Fetch 8–12 extra depth-only views for the 10k objects: ~20–30 GB, done on the Mac and
  rsynced as before (Adroit compute nodes have no internet).
- **No OpenSketch strokes in the stroke model** (see §4.1). Stroke statistics must come from
  parametric noise or a non-OpenSketch source.
- Training mix, sampled per view (extends the existing `canny_fraction` mechanism to a style
  distribution): Informative style 1 / 2 / 3, Canny, our feature lines, and "design sketch" =
  feature lines + random subset of scaffold / guide / see-through / hatching effects, each
  stylised. Start around 40% design-sketch.
- Limitation vs CAD2Sketch: our construction lines are inferred from the final geometry, not from the
  modeling steps that built it, so they are generic (box, axes) rather than step-specific (profiles,
  extrusion guides).

## 4. Workstream C: new data sources

| Source | What it gives | Fit | Catch |
|---|---|---|---|
| **CAD2Sketch** (Hähnlein, Li, Mitra, Bousseau; SIGGRAPH Asia 2022) | ~6,000 synthetic concept sketches with construction lines, paired with normal maps: 2,000 train + 300 test procedurally generated CAD models × 3 three-quarter views; plus 108 ABC test sketches. Paper: "Code and data available at https://ns.inria.fr/d3/cad2sketch/" | Closest match to designer style | Labels are normals, not depth (use our normal loss). Simple grammar shapes. **Style overlap with our test set (§4.1).** Release contents unverified: the project page failed to load for us. |
| CAD2Sketch **code** on ABC / DeepCAD CAD sequences | unlimited sketches with construction lines from real CAD models; we can render depth ourselves | best long-term source of true construction lines | needs Onshape sequence access + their pipeline; replace the stroke library (§4.1) |
| **ABO** (Amazon Berkeley Objects) | 7,953 artist-made product meshes (glTF), free download | product-design objects like OpenSketch's (mixer, hairdryer, vacuum) | we render views + depth (Blender on Adroit); CC BY-NC 4.0 |
| Full Objaverse meshes | ~800k meshes | meshes allow exact hidden lines for §3 | more of the same objects; only worth it for mesh-based line rendering |
| **ProSketch-3D / AmateurSketch-3D** | real human sketches of ShapeNet chairs (and lamps), several viewpoints | **evaluation**: real human sketches with renderable dense true depth | chairs/lamps only; reported counts disagree across papers; needs ShapeNet access |

### 4.1 CAD2Sketch vs OpenSketch: leakage check

From the CAD2Sketch paper (ACM TOG 41(6), art. 279):

- **Shapes: low risk.** Training CAD sequences come from "a simple shape grammar … 2000 models for
  training, and 300 for testing", plus 108 ABC models for testing. OpenSketch objects were re-modeled
  in CAD only for the perceptual study: "We then chose 3 objects that we could re-model using CAD
  operations". Two OpenSketch test sets of 6 sketches each (designers D1, D3) were used for
  evaluation only. To verify once we have the release: the 3 re-modeled objects are not in the
  training set.
- **Stroke style: real leakage.** Stylisation copies strokes from OpenSketch: "using the 107
  first-view concept sketches of OpenSketch as a stroke library". Stroke shapes are copied (ICP
  against "all strokes in the library"), opacity profiles are copied, and overshoot and aim
  statistics are fitted per OpenSketch designer, using OpenSketch's calibrated cameras. **Our
  OpenSketch protocol is exactly those first-view concept sketches (105 of them).** CAD2Sketch
  training images therefore contain stroke shapes lifted from our test drawings.

Options, in order of preference:

1. **Regenerate with the CAD2Sketch code and a non-OpenSketch stroke model** (our parametric strokes
   from §3). Keeps their construction-line selection, the valuable part, with no test pixels.
2. Use the released sketches, but treat OpenSketch as **contaminated** for those runs. Report the
   human-sketch result on a clean benchmark (ProSketch / AmateurSketch) instead, and label any
   OpenSketch number "style-contaminated".
3. Not acceptable: using the released data and reporting OpenSketch as a clean held-out result.

## 5. Evaluation

Decisions (2026-12-10):
- **DifferSketching is the primary human-sketch evaluation.**
- **OpenSketch is the secondary evaluation**, reported for every run. The first-view protocol is marked
  contaminated for runs that see CAD2Sketch data; the second-view sketches are reported alongside as
  "low contamination".

| Eval set | Size | True depth | Status |
|---|---|---|---|
| G-Objaverse test (in-domain) | 210 objects | dense | unchanged |
| OpenSketch view 1 concept (current protocol) | 105 sketches, 12 objects | sparse landmarks | **contaminated** for CAD2Sketch runs (stroke library) |
| **OpenSketch view 2 concept** ("rest of the set") | 105 sketches with view-2 cameras and landmarks | sparse landmarks | not in the CAD2Sketch stroke library, so no copied strokes. Same designers and objects, so designer-level style statistics still overlap: call it "low contamination", not clean |
| **DifferSketching** (primary new human eval) | 3,620 sketches of 136 objects, 108 people (70 novices, 38 professionals), registered to their 3D models | dense, rendered from the registered model at the sketch view | to set up; confirm the camera parameters are in the release; check its 3D models for overlap with G-Objaverse / ABO |
| ProSketch-3D / AmateurSketch-3D | chairs (+ lamps), ShapeNet | dense, rendered | secondary; narrow categories |

DifferSketching is the best replacement: real human sketches, both novices and professionals, many
more objects than OpenSketch, and dense depth instead of sparse landmarks. Non-commercial research
licence. Project: https://chufengxiao.github.io/DifferSketching/

Other rules: split each human set by object (selection vs held-out), freeze the split, report object
bootstrap 95% CIs.

## 6. Experiments

Fixed in every run: depth head + unfrozen backbone (the recipe that moved transfer most), seed
20261207, lr 1e-6, **50,000 updates** (= 5 epochs of 10k objects, one random view per object per
step), so the arms differ only in data and masking. "Mask" = background-farther loss + mask channel
+ masked evaluation. "No mask" = current behaviour (background excluded from the loss, unsupervised).

| # | Training data | Mask | Stage |
|---|---|---|---|
| E1 | CAD2Sketch | no | 1 |
| E2 | CAD2Sketch | yes | 1 |
| E3 | G-Objaverse 10k + synthetic construction lines | no | 2 |
| E4 | G-Objaverse 10k + synthetic construction lines | yes | 2 |
| E5 | ABO (rendered on Adroit) + synthetic construction lines | no | 2 |
| E6 | ABO (rendered on Adroit) + synthetic construction lines | yes | 2 |
| E7 | all three mixed | no | 2 |
| E8 | all three mixed | yes | 2 |
| E9 | all three mixed, **equal weight per source** (1/3 each) | better of E7/E8 | 2 |

Gate between stages: E1 or E2 beats pretrained on the DifferSketching selection split (OpenSketch
view-2 as supporting evidence).

Reference points already run: pretrained, depth-backbone-full (500 objects), depth-n10000-e5.

### Data counts

| Source | Training objects | Images (views) | Labels | Held-out test |
|---|---|---|---|---|
| G-Objaverse (`shape-adaptation-10k-v1`) | 10,000 | 40,000 (4 views each) | depth, normals, camera, mask | existing 210 objects (+20 val) |
| CAD2Sketch (paper numbers, release unverified) | 2,000 grammar shapes | 6,000 (3 three-quarter views each) | **normal maps only** (+ mask from normals) | its 300 test shapes + 108 ABC sketches |
| ABO | 7,953 meshes; plan ~7,650 train / ~300 test | ~30,600 train + ~1,200 test at 4 views each (we choose the count) | depth, normals, camera, mask (we render) | ~300 objects |
| **Mixed (E7/E8)** | **~19,650** | **~76,600** | | union of the three test sets |

Notes:
- Training draws one view per object per step, so per-step sampling is by object. Mixed runs sample
  sources in proportion to object count by default (~51% G-Objaverse / 10% CAD2Sketch / 39% ABO).
  E9 repeats the mixed run with equal weight per source (1/3 each), using whichever mask setting
  wins E7 vs E8.
- At 50,000 updates, CAD2Sketch alone is ~25 passes over its 2,000 shapes (overfitting risk); ABO
  ~6.5; G-Objaverse 5. Track the validation curve; if E1/E2 overfit, also report the best checkpoint
  chosen on CAD2Sketch's own validation shapes.
- CAD2Sketch needs a direct normal-map loss (new code, approved): angular error between the normals
  implied by predicted depth and the label normal map, inside the mask; the depth terms are switched
  off for its samples. Its camera intrinsics are needed if normals are expressed in camera space; to confirm from
  the release.
- ABO and G-Objaverse are both 3D-object collections; check for duplicate shapes (e.g. compare
  rendered silhouettes) before freezing the ABO split, and check DifferSketching's models against both.
- ABO rendering on Adroit: Blender (headless) on GPU nodes; compute nodes have no internet. The full
  `abo-3dmodels.tar` is 165.6 GB, far above the ~25 GB left of the 93 GB scratch quota. But the bucket
  also serves each mesh separately (`3dmodels/original/<x>/<id>.glb`, ~5–45 MB each), so: download a
  batch of meshes on the Mac, rsync to Adroit, render, delete the meshes, repeat (approved). Keep only
  the renders (~1 MB per object at 4 views; ~8 GB total).
- CAD2Sketch release (checked 2026-12-10): `cad2sketch_dataset.gz` (2.5 GB) at
  https://repo-sam.inria.fr/d3/cad2sketch/ ; code at https://gitlab.inria.fr/D3/cad2sketch .

## 6b. Implementation status (2026-12-10)

**Training code.** `geometry_loss` gains `background_weight` (hinge: background pixels must be predicted at least
5% farther than the farthest object point of that image), `mask_weight` (class-balanced BCE on a new zero-initialised
`MaskHead`, 405,700 parameters, saved in head-only checkpoints) and `label_normal_weight` (1 - cos between
depth-derived normals and normal-map labels, for sources that only have normals). `MixedDataset` samples sources in
proportion to their training objects (`source_weighting: objects`) or equally (`equal`), deterministically per
(seed, epoch, index). Tests: `tests/test_masking_sources.py`, `tests/test_cad2sketch.py`, `tests/test_design_sketch.py`.

**CAD2Sketch depth.** The release has meshes and normal maps but no depth or cameras. The camera is reconstructed
from the authors' code (bbox centre/diagonal of the last `shape_N.obj`, spherical eye, `gluLookAt` up = +z, fovy 45 deg,
256 px) and checked per view against the released normal map (mask IoU >= 0.98, median normal error <= 2 deg; observed
IoU ~1.0 and 0.1-0.3 deg). Accepted views get ray-cast depth, so E1/E2 train with the same depth loss as every other
source; the normal-map loss stays available. Converter: `scripts/prepare_cad2sketch.py`; version `cad2sketch-v1`
(200 test / 20 validation / rest train, by object).

**DifferSketching protocol** (`scripts/prepare_differsketching.py`, `data/differsketching/protocol.json`, frozen).
No cameras are released, so each of the 362 reference renders gets a 7-parameter perspective camera fitted to its
silhouette (coarse search over 400 directions x 24 rolls, Nelder-Mead on IoU, shading correlation to break mirror
ties), then exact ray-cast depth at 400 px. 301 views pass the IoU >= 0.95 gate (61 rejected, mostly thin lamps/legs).
Result: **3,010 sketches on 125 models**, split by model and stratified by category into selection (42 models, 1,030
sketches) and held-out (83 models, 1,980). Inputs: stroke-registered sketches (default), global-registered and original.
Metric: depth ordering inside the true mask (primary), AbsRel after median scaling, normal error; macro-averaged over
models. Overlaps: the 20 chairs and 13 lamps are ABO models (excluded from ABO training by geometric matching), and
Industrial_Component OS_bumps is OpenSketch's bumps.

**OpenSketch v2.** `scripts/benchmark_opensketch.py --view 2` uses the second-viewpoint concept sketches (not the
107 first-view sketches CAD2Sketch copied strokes from). v1 numbers for CAD2Sketch-trained arms are marked contaminated.

**Design sketches** (`sketch_depth/design_sketch.py`, `scripts/prepare_design_sketches.py`). Drawn from true depth,
mask, camera and the object's bbox (0.5-99.5 percentile of its points over all views; G-Objaverse's metadata bbox does
not line up with world coordinates for many objects). Feature lines (silhouette, depth jumps, creases > 35 deg) are
pen-stylised (wobble, 1-3x overdraw, gaps, pressure); construction lines add the see-through bbox scaffold, vanishing
guides and centre axes. Line opacity is random and independent of depth. Stored as a drawing cache like Informative
Drawings, seeded per object/view.

**ABO** (`scripts/abo/`). Headless Blender 4.2.3 LTS on Adroit imports each `.glb` and ray-casts depth (BVH) in
G-Objaverse's exact conventions (z-up, max extent 0.9, f = 711.1 px at 512, radius 1.5-2.0, elevation 0-45 deg, 4 views
90 deg apart), written in G-Objaverse's on-disk format so the existing loader and reprojection QC apply unchanged
(test objects: median cross-view depth error 0.05-0.45%). RGB is flat grey shading (textures unused). Rugs and wall art
(1,416 flat items) are dropped: **6,537 models**, processed in 22 batches of 300 (download, render, delete meshes).

## 7. Open questions

- DifferSketching: camera parameters per sketch, model sources, download size.
- What exactly the CAD2Sketch dataset archive contains (cameras? masks? which stroke library?).
- How many `campos_512_v4` views per object we can fetch cheaply for see-through outlines.
- ProSketch / AmateurSketch access and licence; ShapeNet terms.
- Whether to supervise normals directly (CAD2Sketch gives normals only) via the existing
  `depth_normal_loss`, or add a normal output.

## References

- CAD2Sketch paper: https://repo-sam.inria.fr/d3/cad2sketch/cad2sketch_paper.pdf
- OpenSketch: https://repo-sam.inria.fr/d3/OpenSketch/
- ABO: https://arxiv.org/abs/2110.06199 ; https://registry.opendata.aws/amazon-berkeley-objects/
- ProSketch / AmateurSketch: https://arxiv.org/abs/2006.09694
- DifferSketching: https://arxiv.org/abs/2209.08791 ; https://chufengxiao.github.io/DifferSketching/
- ABC: Koch et al., CVPR 2019. DeepCAD: https://arxiv.org/abs/2105.09492

## 6c. Loss, multi-task and field-of-view ablations (2026-12-11)

Motivation: E1/E2 improve DifferSketching depth ordering but worsen AbsRel and normals, and the AbsRel loss
grows as the human sketch's fitted camera gets narrower (DifferSketching median FOV 24 deg vs 40-45 deg in
training; Spearman(FOV, AbsRel change) = -0.21 for E1, -0.35 for E2 mid-run).

Code (all off by default; arms differ from E2 in one setting and stop at 23,880 updates, E2's matched peek):
- `normal_steps`/`normal_max_jump`: multi-scale depth-normal loss (1, 2, 4 px; occlusion edges dropped).
- `virtual_normal_weight`: virtual-normal loss (Yin et al. 2019), long-range triplets, scale-invariant.
- `rank_weight`: depth-ordering loss on misordered pairs only (smooth hinge on log depth; does not inflate spread).
- `camera_weight` (+ `camera_head.*` trainable): multi-task camera supervision; `mode: joint` trains the point head.
- Weights from the Adroit smoke test: normal 1, virtual normal 1, rank 10, camera 1 (scripts/adroit/make_ablation_configs.py).
- Arms A1-A5 (losses / multi-task) and F1-F4 (fixed vs FOV-varied re-renders) in configs/sketchdata.

FOV re-render (scripts/render): Blender BVH ray casting of CAD2Sketch final meshes and the G-Objaverse 10k
Objaverse meshes. Each object gets 4 camera directions (G-Objaverse conventions) rendered twice: fixed 39.6 deg
(control) and U(15, 55) deg with the camera distance scaled to keep framing (dolly zoom). Views carry their
own focal length (`focal_px_512`, read by sketch_depth.geometry.camera). Versions inherit the parent's splits;
`--match` keeps the fixed and FOV sets object-identical (a narrow-to-wide view pair can fail the 80% reprojection
bar from sampling alone). CAD2Sketch's own drawings exist only for its 45 deg cameras, so F1/F2 use our design
sketches and F2 is compared with F1, not with E2.

### 6d. Ablations rebased on E3, gradient-balanced weights, checkpoint snapshots (2026-12-11)

- **Why rebased:** E3 at step 10,000 (G-Objaverse 10k + design sketches) beat every CAD2Sketch arm on DifferSketching (selection split, depth head): ordering 80.9 (+8.0 [+5.5, +10.8] vs pretrained), AbsRel +0.003, normals −1.5°. A1–A5 and F1–F4 now modify E3 and stop at 20,000 updates. The baseline is E3 at step 20,000 (`runs/sketchdata/E3/peek/step20000`): ordering 80.80, AbsRel 0.0308, normal error 31.15°.
- **E4** (E3 + mask/background) is the mask ablation; it runs on Adroit after E2.
- **Loss weights:** `scripts/calibrate_loss_weights.py` measures each term's backbone gradient relative to the depth loss (48 samples). Each weight is set so the term's gradient is half the depth loss's:

  | Term | Weight |
  |---|---|
  | depth-normal | 0.35 |
  | virtual normal | 0.2 |
  | ranking | 3.5 |
  | camera | 12 |

  The earlier 1/1/10/1 made the normal terms 1.5–2.4× the depth gradient and left the camera term at 0.04×. Results are in `runs/sketchdata/calibration/`.
- **Snapshots:** with `snapshot_every: 10000, snapshot_keep: 2`, the trainer writes weights-only `snapshots/stepNNNNNN.pt` (3.8 GB). These are usable for evaluation and as initial weights, but cannot resume a run.
  - On the Mac, `python -m scripts.pull_snapshots --loop 600` copies each snapshot, checks its SHA-256, deletes the remote copy, and scores it on the DifferSketching selection split (mps, about 22 minutes).
  - It ranks snapshots by ordering accuracy, subject to guards: AbsRel at most 0.01 and normal error at most 2° worse than pretrained.
  - It keeps snapshots up to a 200 GB budget in `~/vggt-sketch-checkpoints`, always keeping each arm's best (`leaderboard.json`).
- **Schedule:**

  | Machine | Runs |
  |---|---|
  | AWS | A3 → A2 → A1, after E3 |
  | Adroit | E4 after E2; A4 after E4; E6 after E5; A5 after E6 |
  | ionic | arms move here once the environment is set up; duplicates are cancelled |
- **Runs started before `snapshot_every` existed** (E3 on AWS, E5 on Adroit): `scripts/snapshot_last.py` makes a snapshot from `last.pt` once per 10,000-step bucket. The puller calls it with `--legacy aws:E3 adroit:E5`.
- **E2 final** (DifferSketching selection, depth head): ordering +2.0, down from +4.6 at step 23,880. Like E1, the gain peaked mid-run and faded. This is why every 10,000-step snapshot is scored and the best one kept, rather than trusting the last checkpoint.
- **Adroit capacity:** gpu-short (4 GPUs) applies only to jobs of 4 hours or less, so 6-hour arms go to gpu-medium (2 GPUs). Disk also limits us to about two concurrent runs, since each live run needs an 11 GB checkpoint with optimizer state against a 100 GB quota. Queue: E4 + E5 running, then E6, F1, F2, A4, A5. F1/F2 data was copied from AWS (1.6 GB).
- **W&B mirror** (`scripts/wandb_sync.py`, Mac, every 10 minutes): uploads to `<wandb-entity>/vggt` on the CoreWeave W&B host. Run it with `WANDB_BASE_URL=https://api.forge.coreweave.com`.
  - **Scope:** every collection on every host (sketch data, Adroit benchmark, geometry, informative and recipe suites, shape adaptation, OpenSketch/shape-audit evaluations), as about 70 runs.
  - **Names:** an experiment ID where one exists, otherwise the arm folder name. The Adroit benchmark's old plan IDs are recorded as `config.plan_id = bench-XX`.
  - **What it logs:** training curves (50-update means), epoch validation scores, snapshot and peek DifferSketching scores (`eval/step` axis), and every results file flattened into the run summary.
- **Ionic:** `/n/fs/scratch/<netid>/vggt-benchmark` holds a copy of the Adroit workspace with the same Python 3.12.7 environment. Jobs use `scripts/ionic/e.sbatch` (account allcs, partition cs, A6000, not preemptible).
  - Ionic has A1, A2, A4, A5, F1, F2, E6. E6, F1, F2, A4 and A5 are also queued on Adroit; A1 and A2 are also queued on AWS after A3.
  - `scripts/dedupe_arms.py` (Mac, every 5 minutes) keeps whichever copy starts first. It cancels pending duplicates, and marks the arm `ELSEWHERE` on AWS so `queue.sh` skips it.

### 6e. Five compute sources, E9 decision, Modal (2026-12-11, ~4 am)

- **Compute:**

  | Source | Location | Hardware | Arms |
  |---|---|---|---|
  | Adroit | `/scratch/network/<netid>/vggt-benchmark` | 2 GPUs in gpu-medium | E4, E5, then E7, E8 |
  | ionic | `/n/fs/scratch/<netid>/vggt-benchmark` | A6000, partition cs | A1, A2, A4, A5, F1; backups for E6, E8 |
  | AWS 1 | | L40S | E3, then E9 |
  | AWS 2 | | L40S | A3, then E6 |
  | Modal | volumes `vggt-data2` / `vggt-runs` | A100 80GB | F2 (`scripts/modal/app.py`) |

  Pending duplicates are resolved by `scripts/dedupe_arms.py`. Host logins and addresses live in `~/.config/vggt-sketch/hosts.json` on the Mac, not in the repo.
- **E9 mask setting:** E9 uses no mask, decided from E3 vs E4 rather than waiting for E7 vs E8, so E7–E9 can run in parallel. At 10k updates the mask changed DifferSketching ordering by +0.1 and AbsRel by +0.006 (worse).
- **Modal data:** the original volume type caps a volume at ~500k files, and the workspace has ~560k. So the data lives on a VolumeFS v2 volume (`vggt-data2`), uploaded as four tar archives from Adroit and unpacked by `app.py::unpack`.
- **ionic start-up:** the loader checksums every input file. At ~35–55 ms per file on ionic's network scratch, the G-Objaverse recipe takes about 2 hours before training starts.
