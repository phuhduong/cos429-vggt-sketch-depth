# Sketch-data experiments (E, A, F series): what was run, on what, and how

A reference for the experiments on branch `worktree-fov-loss-ablations` (December 10–11, 2026), written to
accompany the repository overview, which predates them. Numbers are in `results/advisor-tables-2026-12-11.md`;
the design rationale is in `docs/sketch-data-plan.md`. Every statement below was checked against the configs
(`configs/sketchdata/*.json`) and code named in it.

## 0. Corrections to the repository overview

| Overview says | For these experiments |
|---|---|
| "All the VGGT experiments use [Canny edges]" | Canny was only the first geometry suite. The learning-rate and recipe suites used Informative Drawings. The E/A/F series uses procedural **design sketches** (section 3), plus CAD2Sketch's own drawings in E1/E2. |
| Recipe: 5 epochs, LR 1e-5, backbone frozen, last checkpoint | The aggregator (VGGT's 24-block transformer) **and** the depth head train at LR **1e-6**, for 20,000 or 50,000 updates on 2k–18k objects (section 2). Final and best snapshots are both reported. |
| "OpenSketch is the only human test" | **DifferSketching** (real human sketches of 3D models, novices and professionals) is now the main human benchmark, with a selection split (picks checkpoints) and a held-out split (reported). OpenSketch is kept as a second check, views 1 and 2. |
| Data comes "from the public Hugging Face release" | G-Objaverse files come from the dataset's Alibaba Cloud storage bucket (`sketch_depth/source.py`, `BASE`). Objaverse meshes for the re-renders came from Hugging Face. |
| Datasets: 500/1,000-object G-Objaverse versions, OpenSketch | Also: G-Objaverse 10k, CAD2Sketch, ABO, re-rendered CAD2Sketch and G-Objaverse sets, DifferSketching (section 3). |
| Frozen DINOv2 "gets within a few points" of VGGT | That compares with VGGT on Canny edges (75%). On Informative Drawings, the nearest style to the backbones' input, VGGT scores 79.5 pretrained and 81.6 fine-tuned versus DINOv2's 70.0 (and 25° vs 38° normal error). Still not a controlled comparison. |

## 1. Question

Can fine-tuning VGGT-1B on synthetic sketches with exact geometry make it better at depth from **real human**
sketches, and which matters more: the training data (source, drawing style, views, mask, field of view) or the
training objective (extra losses and heads)?

## 2. Training recipe (shared by every E/A/F arm)

| Setting | Value | Where |
|---|---|---|
| Model | VGGT-1B, public weights, pinned upstream checkout | `sketch_depth/model.py` |
| Trainable | `aggregator.*` + `depth_head.*` (A4 adds `camera_head.*`, A5 adds `point_head.*`); everything else frozen and verified bit-identical after training | configs, `scripts/verify_suite_weights.py` |
| Optimizer | AdamW, LR 1e-6 (fixed), weight decay 0.01, gradient-norm clip 1.0 | `sketch_depth/train.py` |
| Batch | one sketch (one view of one object) per update, no accumulation | `views: 1`, `grad_accum: 1` |
| Precision | bfloat16 autocast on CUDA | `train.py` |
| Resolution | 518 × 518 (VGGT's native size) | `size: 518` |
| Budget | E arms: 50,000 updates. A and F arms: 20,000 updates, compared with E3 at step 20,000 | `max_updates` |
| Epochs | set so the cap is reached: G-Objaverse 5 (10,000 objects), ABO 9 (6,088), CAD2Sketch 26 (1,990), mixed 3 | configs |
| Base loss | VGGT's official depth loss: confidence-weighted regression + multi-scale gradient term | `model.py` |
| Seed | 20261207, one seed per arm | configs |
| Snapshots | weights-only snapshot every 10,000 updates (2 kept on the cluster); all copied to a Mac, checksum-verified, and scored | `train.py`, `scripts/pull_snapshots.py` |

Why LR 1e-6 with the aggregator trainable: earlier runs trained only the head (LR 1e-5) and moved OpenSketch not
at all; a full-backbone run at a higher rate improved in-domain normals but cost OpenSketch ~3 points. A low rate
on the whole transformer gives the model room to adapt to sketches while keeping its pretrained geometry.

## 3. Training data

### 3.1 Sources

| Source | Objects (train / val / test) | Views per object | Labels | Used in |
|---|---|---|---|---|
| G-Objaverse 10k (`shape-adaptation-10k-v1`), Daily-Used category | 10,000 / 20 / 210 | 4 (views 0–3: azimuths 0°, 15°, 30°, 45° at the same elevation, i.e. a 45° wedge of each object) | exact depth, normals, camera, mask (from the dataset's renders) | E3, E4, A1–A5, E7–E9 |
| ABO (Amazon Berkeley Objects), our Blender renders | 6,088 / 20 / 200 | 4 (azimuths 90° apart ± 15° jitter, elevation 0–45°, G-Objaverse camera conventions) | depth by exact ray casting; normals, camera, mask | E5, E6, E7–E9 |
| CAD2Sketch (Hähnlein et al., 2022) | 1,990 / 20 / 200 | 3 three-quarter views | the release has sketches and normal maps; we ray-cast depth and masks from the final CAD mesh with the release camera and check them against its normal maps | E1, E2, E7–E9 |
| CAD2Sketch re-rendered (`c2sfix`, `c2sfov`) | same meshes | 4 | Blender ray casting | F1, F2 |
| G-Objaverse re-rendered (`gobjfix`, `gobjfov`) | 10,230 meshes (from Objaverse on Hugging Face) | 4 | Blender ray casting | F3, F4 |
| G-Objaverse 12-view (`shape-adaptation-10k-v2-12view`) | 10,000 train (val/test keep 4 views) | 12 (views 0, 2, …, 22: every 30° around the object) | as the 10k set | E11 |

Splits are by object, so test objects are never seen from any view. DifferSketching and OpenSketch are never trained on.

### 3.2 Input drawings

- **Design sketches** (`sketch_depth/design_sketch.py`), used for G-Objaverse, ABO and the re-renders. They're generated
  from each view's true depth, mask and camera plus the object's 3D bounding box. **Only the input image is synthetic;
  the labels are the exact originals.** No human strokes are used. Elements, each switched on at random per drawing:
  - feature lines: silhouette and depth discontinuities (always), creases where normals turn more than ~35° (85% of drawings);
  - scaffold: the 12 edges of the bounding box, hidden ones included (85%, opacity 0.25–0.6);
  - perspective guide lines from 2–5 box corners toward 1–2 vanishing directions (60%, opacity 0.12–0.35);
  - box centre axes (50%);
  - pen style: wobble (0.5–2.2 px), 1–3× overdraw, gaps (0–25%), overshoot, varying pressure and width.

  Line darkness never encodes depth.
- **CAD2Sketch drawings** (E1/E2): the release's five styles, one chosen at random per view each epoch. Four of the
  five use stroke shapes copied from OpenSketch's own drawings, so **CAD2Sketch-trained OpenSketch scores are
  contaminated**.

### 3.3 Variation during training ("augmentation")

There is **no geometric or photometric augmentation**: no flips, crops, rotations, scale or colour jitter. The
variation comes from:

1. **View sampling:** each epoch, every object contributes one randomly chosen view (seeded by object and epoch).
2. **Drawing randomness:** which elements appear and how they're stylized differ across views and objects. Each
   view's drawing is seeded by its object/view key and **frozen in a cache**, so the same view always gets the same
   drawing in every epoch. Drawings are not re-randomized per epoch. The exception is CAD2Sketch, whose style is
   re-drawn each epoch.
3. **Source mixing** (E7–E9): each training item first picks a source, in proportion to object count (E7/E8:
   roughly 55% G-Objaverse, 33% ABO, 11% CAD2Sketch) or with equal weight per source (E9), then an object.
4. **Field of view** (F2, F4): perspective strength varies by view (15–55°, with the camera moved to keep the object's
   framing). F1/F3 are matched controls at G-Objaverse's fixed 39.6°.

The 4-view, 45° wedge per G-Objaverse object, plus frozen drawings, means each object offers only 4 distinct training
images. Every E run peaks at 10,000–30,000 updates (2–3 passes) and then declines; E11 tests whether 12 views spread all
the way around the object remove that decline.

### 3.4 Object mask (E2, E4, E6, E8)

A small mask head (LayerNorm + Linear on the last aggregator tokens, predicting 14×14 patches; initialized to zero)
is trained with class-balanced binary cross-entropy against the object mask (weight 0.2). It comes with a background
hinge loss (weight 1.0) that pushes background pixels farther than the farthest object depth.

## 4. Extra losses and heads (A series)

All added to E3's recipe. Weights were set by **gradient calibration** (`scripts/calibrate_loss_weights.py`): on E3's
data at the pretrained weights, each term's gradient on the trainable parameters was measured against the base depth
loss's gradient. Each weight was then set so the term contributes about half the depth loss's gradient.

| ID | Term | Definition | Weight |
|---|---|---|---|
| A1 | multi-scale depth-normal | 1 − cosine between surface normals of predicted and true depth (both lifted with the true intrinsics), at pixel steps 1, 2 and 4; pixels across depth jumps > 5% are skipped | 0.35 |
| A2 | virtual normal (Yin et al., ICCV 2019) | normals of planes through 8,192 random point triplets per image, compared between prediction and truth; near-degenerate triplets rejected | 0.2 |
| A3 | ranking | mirrors the ordering metric: 8,192 pixel pairs with true depth gap ≥ 1%, penalizing misordered pairs (soft margin) | 3.5 |
| A4 | camera head | VGGT's official camera loss; `camera_head.*` also trains | 12 |
| A5 | point head | joint depth + point training (`mode: joint`); `point_head.*` also trains | official joint weights |

Calibration also showed the earlier smoke-test weights (1 / 1 / 10 / 1) would have made the normal terms 1.5–2.4×
the depth gradient and the camera term 0.04×, which is why they were replaced.

## 5. Evaluation

Every finished arm runs the same four stages (`scripts/aws/run_e.sh`):

1. **In-domain:** the dataset's own 210 test objects, view 0: AbsRel after median scale alignment, and normal error.
2. **OpenSketch** views 1 and 2: landmark depth ordering on 105 human drawings of 12 designs.
3. **DifferSketching**, both splits: dense ordering, AbsRel and normal error against the 3D model, per sketch, then
   averaged over models; also broken down by category and by novice vs professional.
4. Depth head and point head are scored separately.

**Checkpoint choice:**
- Every 10,000-update snapshot is scored on the DifferSketching **selection** split only.
- The best one is scored once on the **held-out** split, which never chooses anything.
- A snapshot only counts as "best" if it is no worse than pretrained by more than 0.01 AbsRel and 2° of normal error.
- Both the final checkpoint and the best snapshot are reported.

Scale alignment is the same oracle median alignment as in the overview, so these measure shape, not metric size.

## 6. Scale and compute

About 15 training runs of 20,000–50,000 updates each, every update being one full forward and backward pass of the
1-billion-parameter model.

| Machine | GPU | Speed | Ran |
|---|---|---|---|
| Adroit (Princeton Research Computing, Slurm) | A100 80 GB or A40 | ~0.38 s/update | E1, E2, E4, E5, pretrained evaluations |
| ionic (Princeton CS cluster, Slurm, partition `cs`) | RTX A6000 48 GB | ~0.7 s/update | A1, A2, A4, A5, F1, F2, E6, E7 |
| AWS, two `g6e.2xlarge` instances | NVIDIA L40S 48 GB | ~0.6–0.8 s/update | E3, E9 (first); A3, E8, then E11 (second); also the Blender re-renders (5 parallel processes) |
| Modal (serverless) | A100 80 GB | ~0.5 s/update | F3, F4 |
| Mac (Apple silicon, MPS) | — | ~22 min per snapshot score | scoring all snapshots, data preparation, W&B sync |

Practical notes:
- Adroit's 100 GB scratch quota fits about two live runs, since each run's resumable checkpoint with optimizer state
  is 11 GB.
- On ionic, the loader's per-file checksum pass over network storage takes ~2 hours before training starts.
- On Modal, the data is copied from archives on a volume to local disk in about 2 minutes.
- A watcher cancels duplicate copies of an arm queued on several machines.
- All runs log to W&B (project `vggt`) as `<ID> · <description>`, grouped by series.

## 7. Caveats

- One seed per arm. Differences under ~0.5 ordering point on DifferSketching, and ~1–2 on OpenSketch (12 designs),
  are not established. A paired bootstrap over sketches is being computed for the A arms.
- The A and F arms stop at 20,000 updates. E3's full evaluation at 20,000 is still running, so their OpenSketch
  comparison is provisional.
- Sections 1–2 of the results tables (earlier suites) use G-Objaverse test objects with Informative Drawings input;
  the E/A/F series is scored on DifferSketching. The two are not directly comparable.
- CAD2Sketch's OpenSketch scores are contaminated (section 3.2). Design sketches and ABO contain no human strokes.
