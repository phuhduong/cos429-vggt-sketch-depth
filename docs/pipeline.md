# Training pipeline and host setup

This is implementation documentation, not course report text. The implementation
and tests were generated with AI assistance. Review scientific results and comply
with course disclosure rules; keep the course repository private.

## What is implemented

- PyTorch training against the pinned official VGGT depth/point losses, with
  depth-only, point-only, and joint presets and explicit module/parameter selectors.
- Full architecture checkpoints, epoch-boundary optimizer resume, warm starts,
  exact selected parameter lists, dataset/asset hashes, timestamped run directories,
  JSONL metrics, and optional W&B logging.
- Immutable CSV dataset versions with train, validation, test, and excluded labels.
  Every view of a canonical Objaverse object stays in one split. The split operation
  uses 70/10/20 by object, with integer rounding; 20 objects gives 14/2/4.
- Selective downloads, normal/depth EXR decoding, camera conversion, reprojection
  checks, RGB-derived sketches, and a lazy PyTorch dataset.
- Single-view and two-view evaluation, both scale protocols, independent depth/point
  scores, worst-k outputs, and an interactive local browser interface.

The first implementation trains on **one device**. Gradient accumulation is available;
multi-GPU DDP is not implemented. Do not launch four independent workers against one
run directory. A 20-object head-only pilot is a good place to measure memory and
throughput before deciding whether distributed training is needed.

## Local installation and UI

Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
bash scripts/setup_vggt.sh
streamlit run app.py
```

Open <http://127.0.0.1:8501>. This browser UI reads data and runs inference **on its
host**. The browser does not upload the dataset to a separate service. By default
the host is this Mac. `SKETCH_DATA_ROOT`, `SKETCH_RUNS_ROOT`, and `VGGT_SOURCE` can
override filesystem locations. The UI can preview data on CPU; the full VGGT-1B
model is large and may require a CUDA machine for practical training. `auto`
chooses CUDA, then MPS, then CPU. CUDA uses bfloat16 autocast when supported;
MPS/CPU use float32. CPU tests use a tiny model, not VGGT-1B quality measurements.

The upstream VGGT checkout is pinned to
`a288dd0f14786c93483e45524328726ab7b1b4ce` and retains its own license. It is
downloaded to ignored `vendor/vggt`; it is not copied into this package.

## Initial 20-object dataset

```bash
sketch-depth pilot
sketch-depth prepare data/datasets/pilot20-overfit-v1 --fetch
sketch-depth stats data/datasets/pilot20-overfit-v1
```

`pilot` deterministically selects 20 mapped Daily-Used objects using seed 42,
excluding assets explicitly labeled Poor-quality. It downloads catalog metadata,
not the entire release. `prepare --fetch` fetches RGB PNG, camera JSON and normal/
depth EXR for views 00000 and 00003 of those objects. Failed downloads remain
`.partial` or are removed; successful files are reused. Missing objects, invalid
depth, and failed pair checks are visible errors, not silently replaced samples.

The initial version has 20 train objects and zero validation/test objects and is
explicitly labeled `overfit`. Its best checkpoint is selected by training loss.
It is a plumbing and memorization sanity check, **not a generalization estimate**.
To exercise the ordinary split path using the same pilot objects:

```bash
sketch-depth pilot --name pilot20-split-v1 --split
```

That gives 14 train / 2 validation / 4 test, but these 20 objects have already been
used in the overfit pilot. Do not evaluate an overfit-trained checkpoint on these
test objects and claim they were unseen. For the main experiment, construct a
larger dataset with a disjoint test set, exclude all pilot objects from that test,
freeze the split before model selection, and use validation for tuning. A pilot
with two validation objects is too small for stable scientific conclusions.

The CSV holds `object_id` (canonical Objaverse UID), `source_id` (release directory/
instance), category labels, split, selected view IDs, and review notes. Dataset
CSVs and version metadata are eligible for Git; raw assets are ignored. Pixel arrays
remain under `data/raw`. `data/index/<object_id>.json` contains relative paths,
checksums, renderer metadata, and geometry checks. Images/EXRs are decoded only
when samples are requested; an initial integrity check streams each file to verify
its hash. Dataset indexes may be extended as more views are prepared, which changes
the asset hash recorded in subsequent runs.

In **Curate**, move through objects, mark their membership and apply it to the draft.
Both train and excluded labels are saved. Freeze a new named version to persist
the CSV; existing frozen versions cannot be overwritten. An object outside the
initial category can be added by release ID or Objaverse UID through the full public
mapping. Fetch/index it, inspect it, and change its label as needed. “Assign included
objects 70/10/20” preserves exclusions. Dataset versions are independent snapshots;
the split rule does not promise that a shape stays in the same split across unrelated
versions. Do not use previously trained objects as an allegedly unseen final test set.
Canonical UID grouping prevents known aliases from leaking; geometrically duplicate
assets with different UIDs still require deduplication before the main experiment.

## Geometry conventions and sketch generation

G-Objaverse renders multiple cameras around one static mesh, so its views share
geometry. The adapter follows the release's [depth-warp example](https://huggingface.co/datasets/3DAIGC/gobjaverse/blob/main/depth_warp_example.py):
camera bases `x,y,z` and `origin` form camera-to-world after the example's two sign
conversions cancel; the fourth EXR channel is camera-axis depth; the official
near-plane mask removes background; focal length is scaled from 1422.222 at 1024px.
This decoder is specific to **campos_512_v4**, not a general EXR/camera importer.
Resize updates intrinsics and uses nearest-neighbor depth/masks with pixel-center
alignment. Original renderer `scale`, `offset`, `bbox`, and FoV fields are preserved.

Preparation checks adjacent selected views in both directions, excluding occluded
surfaces and requiring at least 100 shared visible pixels, median relative depth
error below 2%, and at least 80% within 2%. Two-view datasets refuse a failed default
pair. Training samples other passing adjacent pairs when more views are present;
evaluation always uses the first two listed views and scores the first view A.
These are conversion/overlap checks, not a guarantee of perfect rendering or mesh
quality. View pairs without overlap need a different validation strategy.

Sketch recipe `rgb-canny-white-v1` composites RGB onto white, resizes it, and applies
blur plus Canny edges. It never uses target depth or normals to draw input contours.
This is a deterministic **edge-map baseline**, not a validated simulation of human
drawings; texture edges may remain. Human sketch domain transfer must be tested
separately (see the existing OpenSketch specification). Stroke augmentation and
more sophisticated contour extraction are future experimental variants, not hidden
parts of this baseline.

Targets are transformed to the first camera frame and normalized by the mean norm
of valid points across input views, matching VGGT's scene-normalization convention.
Depth targets use the same scalar. Background is excluded from the loss. Reference
rendering units are retained separately for evaluation.

## Training stages and selecting layers

```bash
sketch-depth train configs/overfit-depth.json
```

The browser's Training runs tab exports JSON configs. `mode` controls the loss:
`depth`, `point`, or `joint`. `trainable` controls parameters; empty/null uses the
selected head(s), keeping the backbone frozen. For example:

```json
{
  "dataset": "data/datasets/pilot20-overfit-v1",
  "mode": "joint",
  "trainable": ["depth_head.*", "point_head.*", "aggregator.frame_blocks.23.*"],
  "init": "runs/PREVIOUS_RUN/best.pt",
  "size": 518,
  "views": "mixed",
  "epochs": 100,
  "lr": 0.00001,
  "device": "cuda"
}
```

Selectors accept parameter globs or module prefixes. Every selector must match;
camera/track parameters are rejected because these three modes do not supervise
those heads. Active shared backbone parameters can be trained in any mode. Only
selected heads are run during training, but **all heads are retained in checkpoints**.

For depth → point → joint sequential training, initialize the point stage from the
depth checkpoint and the joint stage from that point checkpoint. With a frozen
backbone, this preserves the trained depth head while training the point head.
If the point stage also changes the backbone, depth performance can change even
when the depth head is frozen. Two independent checkpoints cannot simply be averaged
or merged when their shared backbone differs; this implementation uses one parent
checkpoint per run. Independent ablations should each start from `pretrained` and
use the same data and budget. Joint warm starts are separate experiments.

The official depth objective uses confidence, regression, and multiscale gradient
terms; point mode uses confidence, regression, and normal terms. Both use the
official example's 0.98 quantile filter. Configurable `depth_weight` and `point_weight`
default to 1. Batch size is one object, with configurable `grad_accum`. `views` may
be `1`, `2`, or `"mixed"`. Training sampling is seeded by object and epoch; validation
pairs are fixed by the CSV. `size` must be divisible by 14. Initial defaults use 518.

Held-out checkpoint selection averages objects equally across one- and two-view
conditions. Depth mode selects by median-aligned AbsRel. Point mode selects by
median-aligned point L2 normalized by the reference scene scale. Joint mode sums
these two values. Test metrics never select checkpoints. The trainer writes local
metrics even with W&B disabled.

Each run is indexed as `<UTC-start>_<mode>_<selected-parameter-hash>` under `runs/`.
`run.json` records exact parameter names, configuration, parent, code commit/dirty
flag, upstream commit, dataset hash and asset hashes. `best.pt` and `last.pt` contain
full model weights, optimizer state, epoch, RNG state and signature. Set `resume`
to `last.pt` for epoch-boundary continuation with identical settings and data; set
`init` to warm-start a new stage with a fresh optimizer. Resume creates a new run
linked to its parent. Interrupted partial epochs restart from the last saved epoch.
Use a total `epochs` greater than the completed epoch when resuming.

Export weights loadable into the original complete VGGT architecture:

```bash
sketch-depth export runs/RUN/best.pt runs/RUN/model.pt
```

## W&B

```bash
source .venv/bin/activate
wandb login
```

Enter your W&B API key interactively; do not put it in configs, Git, or chat.
Set `wandb_mode` to `online`, `wandb_project` to your project, and `wandb_entity` to
your username/team. The trainer records loss terms, epoch/step, selection score,
best score, learning rate, gradient norm, and run provenance. Checkpoints stay on host disk; they are not
automatically uploaded as multi-gigabyte artifacts. See [W&B setup](https://docs.wandb.ai/models/quickstart).
For disconnected hosts, set `wandb_mode` to `offline`, then run `wandb sync` on the
generated offline run directory when connected. Default `disabled` needs no account.

G-Objaverse URLs and the public VGGT model are unauthenticated downloads in this
workflow. No AWS credentials are needed for them. If a mirror or an institutional
network requires authentication, configure that locally rather than pasting keys.
The first `pretrained` load downloads the large `facebook/VGGT-1B` weights; preparing
the dataset does not download model weights.

If `data/models/VGGT-1B/model.safetensors` and `config.json` exist, `pretrained`
loads that local snapshot without network access. `VGGT_WEIGHTS` can override this
directory. `download-provenance.json` records its Hugging Face revision.

### Local MPS inference benchmark

With the model snapshot and pilot prepared, run from a normal Mac terminal with
access to the Metal GPU:

```bash
python scripts/benchmark_mps.py
```

This evaluates the unmodified pretrained model at 518px in float32 on all 20 pilot
objects: sketches/RGB crossed with one/two views, totaling 80 predictions plus a
warmup. It writes timing, observed post-inference GPU allocation (not a peak-memory
measurement), both calibration protocols, and NPZ outputs under a timestamped
`runs/mps-baseline-*` folder. No model weights are changed. These are pilot objects,
not a final held-out benchmark or hand-drawn sketches.

The Evaluations tab reads these reports. To produce plots and the diagnostic that
substitutes ground-truth intrinsics while keeping the same predicted depths:

```bash
python -m pip install -e '.[analysis]'
python scripts/analyze_mps.py runs/mps-baseline-TIMESTAMP
```

Use `--input-mode rgb` on `sketch-depth eval` for the matching RGB control.

## Both evaluation protocols

```bash
sketch-depth eval data/datasets/pilot20-split-v1 --weights pretrained --out runs/baseline-eval --k 10
sketch-depth eval data/datasets/pilot20-split-v1 --weights runs/RUN/best.pt --out runs/tuned-eval --k 10
```

Each command scores A alone and A+B, always evaluating A. It reports:

1. **Median alignment:** `s = median(reference Z) / median(predicted Z)` over valid
   reference foreground. This is an oracle shape/depth evaluation, not a test of
   absolute scale prediction.
2. **Known distance:** choose two deterministic well-separated reference foreground
   pixels independent of model predictions. Compute their reference 3D distance L,
   then `s = L / ||P_pred(a) - P_pred(b)||`. Apply this scalar to predicted points
   and depths, excluding both anchor pixels from the scoring mask. This simulates
   being given one dimension at deployment; it is not unaided metric reconstruction.

Depth-head geometry is unprojected with **predicted** intrinsics by default. The
optional `--oracle-intrinsics` diagnostic uses reference intrinsics and is labeled
separately. Raw point-head outputs are scored independently, using their first-camera
Z for depth and their XYZ for point error. The two heads have independent predicted
scales; fitting one head's scale and applying it to the other is not assumed valid.
No rotation or translation fitting is performed; the point metric evaluates
agreement in the common first-camera frame. Scale cannot fix an incorrect shape,
orientation, or camera model.

Reports contain AbsRel, depth RMSE, point L2, per-object scales, calibration pixels,
failures, and worst k separately for each protocol/head/view count. Invalid foreground
predictions count as explicit failures and invalidate the aggregate for that group,
instead of quietly deleting pixels/objects. All objects have equal weight. First-view
arrays are saved in compressed NPZ files for the browser's failure viewer.

Distances and errors are in **G-Objaverse rendering units**, not established meters.
The original asset scaling metadata can explain normalization, but arbitrary source
mesh units do not establish physical size. Physical-unit claims require verified
dimensions or another physical calibration.

## Moving the host to AWS

The code uses paths relative to the chosen data root, so raw assets do not need to
be rewritten when copied to another host. Use an EC2 image with a working NVIDIA
driver and a PyTorch CUDA build suitable for that driver. Copy code without the
Mac virtual environment, then install fresh Python dependencies on Linux.

From the Mac (replace placeholders):

```bash
rsync -av --exclude '.venv' --exclude '.git' --exclude 'vendor' \
  --exclude 'data' --exclude 'runs' --exclude 'wandb' \
  ./ USER@EC2_HOST:~/cos429-vggt-sketch-depth/
rsync -av --partial data/ USER@EC2_HOST:~/cos429-vggt-sketch-depth/data/
rsync -av --partial runs/ USER@EC2_HOST:~/cos429-vggt-sketch-depth/runs/
```

On EC2, enter the copied project, create/activate a virtual environment and run
`bash scripts/setup_vggt.sh`. Verify `torch.cuda.is_available()` and the visible
GPU memory. Set training `device` to `cuda`; keep dataset/run paths relative or
update them to the mounted EBS filesystem. Run `wandb login` on EC2 if using online
tracking. Resume only when signatures match; use `init` for a new configuration.

Run `streamlit run app.py` inside a persistent terminal session such as tmux.
Keep the server bound to localhost. From the Mac:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@EC2_HOST
```

Open <http://127.0.0.1:8501>; the UI now uses EC2 files and compute. Stop the local
8501 server first or use a different local tunnel port. There is no need to expose
8501 in an EC2 security group. Use your existing authorized SSH/SSM access; the
training package itself does not need IAM administration permissions. EBS is local
storage; copying to an S3 backup needs permissions only on that project bucket.
Training processes should run separately from the UI in a persistent session.

## Verification and current boundaries

```bash
pytest -q
```

Tests exercise disjoint/immutable versions, real EXR decoding on synthetic fixtures,
camera/depth normalization, reprojection failures, both calibration protocols,
invalid predictions, official VGGT losses, selected-parameter updates, checkpoint
resume, evaluation and worst-k output with a tiny test model. These tests do not
establish VGGT convergence, quality, or CUDA memory needs. The real 20-object pilot
is separately downloaded and checked with the same reprojection adapter.

OpenSketch evaluation remains the design specification in `opensketch-benchmark.md`;
this implementation's evaluator targets G-Objaverse. Object category summaries
show source labels and missing labels; no demographic annotations are invented.

## 250-object RGB/sketch multi-view pilot

This evaluation-only pilot uses 250 distinct objects in eight conditions: RGB or
synthetic sketches, each with one through four input views. The nested view order
is `00000,00003,00001,00002`; every score uses the first view as its reference.
No model parameters are updated. Three/four-view loading is currently supported
for evaluation, not the training configuration.

```bash
python scripts/prepare_pilot250.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u scripts/benchmark_multiview.py
python scripts/report_multiview.py figures
python scripts/report_multiview.py pdf
```

The last command needs ReportLab and Pillow. The figures command needs the
project's Matplotlib, PyTorch and OpenCV environment. On this host ReportLab is
also available in the Codex bundled Python runtime. MPS requires host GPU access.
Preparation is resumable and freezes `data/datasets/pilot250-eval-v1`. The
benchmark resumes saved per-object/condition predictions under
`runs/mps-pilot250-v1` only when the data/model/protocol signature matches.
`progress.json` tracks the running inference count; `benchmark.json` records
completion. CPU fallback is not enabled by the benchmark.

The report generator refuses incomplete runs unless explicitly given
`--allow-partial`, which writes a clearly labeled draft. Complete runs produce
`output/pdf/vggt-250-object-multiview-report.pdf`, boxplots and eight worst-case
comparison images, plus `per-object-metrics.csv` and `summary-statistics.csv` in
the run directory. Primary min/max values describe **per-object mean foreground
AbsRel after reference-median scale alignment**, not per-pixel extrema or
unaided metric depth. Both heads and both scale protocols remain in the CSVs.
Pixel extrema are separate fields. Boxplots retain outliers and use a log axis.

This pilot is not an independent final held-out evaluation: its candidate pool
includes the earlier pilot objects, and VGGT pretraining overlap is unknown.
Its sketches are RGB-derived Canny edges, not human drawings. Reference camera
depth is measured in rendering units; it is not verified to be in meters.
