# Index: what is where

A map of this repository for people and coding agents picking it up. The project fine-tunes VGGT-1B to predict depth
from a single sketch of an object and measures it on human sketches. Last updated December 13, 2026.

## Start here

| If you want | Read |
|---|---|
| One table of every run: what it changed and how it scored | [EXPERIMENTS.md](EXPERIMENTS.md) |
| Every result table, with confidence intervals and takeaways | [results/advisor-tables-2026-12-11.md](results/advisor-tables-2026-12-11.md) (sections 1–12; "Key findings to keep" at the top) |
| One headline row per finished run, vs pretrained | [results/sketchdata.md](results/sketchdata.md) |
| Why the experiments were chosen, datasets, evaluation protocol | [docs/sketch-data-plan.md](docs/sketch-data-plan.md), [docs/sketch-data-experiments.md](docs/sketch-data-experiments.md) |
| Ideas not yet run, with the evidence for and against | [docs/future-plans.md](docs/future-plans.md) |
| How to set up, train and evaluate | [docs/pipeline.md](docs/pipeline.md) |

## Metrics and test sets

- **Ordering**: depth-order accuracy over random pixel pairs on the object (%, chance 50). **AbsRel**: absolute relative
  depth error after median scaling. **Normals**: mean angular error of normals derived from depth (degrees). Code:
  `sketch_depth/shape_metrics.py`.
- **DifferSketching** (main test set): 3,010 human sketches of 125 3D models, novices and professionals, with dense
  true depth at fitted cameras. Split by 3D model into **selection** (42 models, used for all mid-run checks) and
  **held-out** (83 models, final reporting only). Runner: `scripts/benchmark_differsketching.py`.
- **OpenSketch**: 105 designer drawings of 12 products, sparse landmark ordering only (v1 / v2 = first / second
  viewpoint). Runner: `scripts/benchmark_opensketch.py`.
- **In-domain**: held-out G-Objaverse objects drawn the same way as training.
- Comparisons use a paired bootstrap over 3D models: `scripts/bootstrap_vs_baseline.py`. Seed noise, measured once
  (H1 vs H1s2), is about 1 ordering point and 2° of normals.

## Experiment IDs

Every run has a config at `configs/sketchdata/<ID>.json`. Unless stated: VGGT-1B, aggregator + depth head trainable,
LR 1e-6, one view per sample, 50,000 updates, final checkpoint reported.

| ID | What it is | Results section |
|---|---|---|
| E1, E2 | CAD2Sketch only; E2 adds a mask head | 3 |
| E3 | **Baseline**: 10k G-Objaverse objects, 4 neighbouring views, procedural design sketches | 3 |
| E4 | E3 + mask head | 3 |
| E5, E6 | ABO (Amazon Berkeley Objects) design sketches; E6 adds the mask head | 3 |
| E7, E8 | G-Objaverse + CAD2Sketch + ABO mixed by object count; E8 adds the mask head | 3 |
| E9 | The three sources with equal weight per source | 3 |
| E11 | E3's objects with 12 views spread around each object | 8 |
| E12 | 20k G-Objaverse objects, 4 neighbouring views | 8 |
| A1–A5 | E3 + one loss or head, 20k updates: A1 multi-scale depth-normal, A2 virtual normal, A3 ranking, A4 camera head, A5 point head | 4 |
| F1, F2 | CAD2Sketch meshes re-rendered: fixed 39.6° FOV vs FOV 15–55°, 20k updates | 5 |
| F3, F4 | G-Objaverse meshes re-rendered: fixed FOV vs FOV 15–55°, 20k updates | 5 |
| G1–G6 | E3 + one augmentation: G1 re-draw each epoch, G2 stroke perturbation, G3 camera homography, G4 style mix with Informative Drawings, G5 hatching, G6 all five | 7 |
| V2, V5, V20 | E3's objects with 2, 5, 20 spread views | 8 |
| H1, H1s2 | E9's mix + four augmentations (re-draw, strokes, homography, hatching); H1s2 is a second seed | 9 |
| H2 | E11's 12-view data + the four augmentations | 9 |
| H3 | Three-source mix using the 12-view G-Objaverse set + the four augmentations | 9 |
| H5 | F4's varied-FOV G-Objaverse data + the four augmentations | 9 |
| H6 | H1 + outline gaps and stray strokes (`novice`) | 9b |
| H7 | H1 + darker ink (`ink`) and construction-line dropout (`construction`) | 9c |
| H8 | Combined run: three-source mix with every source re-rendered at FOV 15–55° (G-Objaverse, CAD meshes, ABO) + four augmentations + D2's line loss | 9d |
| D1 | Diagnostic, no training: do lines implied by predicted depth match the sketch? | 11 |
| D2 | H1 + label-free line-consistency loss (`line_weight` 1.3) | 9b |

Older suites (500–1,000 objects, head-only training) are in sections 1–2 of the results file and in
`docs/informative-suite.md`, `docs/recipe-suite.md`, `docs/geometry-suite.md`, `docs/adroit-ablations.md`. The
conventional-backbone and multi-view baselines are in `docs/backbone-baselines.md` and `docs/multiview-baselines.md`.

## Results files

| Path | Contents |
|---|---|
| `results/advisor-tables-2026-12-11.md` | The written results: tables, bootstraps, takeaways. The source of truth for conclusions. |
| `results/sketchdata.md` | Generated headline table, scored training snapshots, mid-run checks. |
| `results/all-results.json` | Every run on every machine: run ids, status, and each results file flattened to `group/metric` values. |
| `results/checkpoint-leaderboard.json` | DifferSketching selection-split scores of snapshots taken every 10k updates. |
| `results/differsketching-samples/<ID>.json.gz` | Per-sketch scores of the final checkpoint (both heads): `sketch_id, head, ordering_accuracy, absrel, normal_mean_deg`. `sketches.json` maps each `sketch_id` to its 3D model, category, expertise and split. Enough to recompute any paired bootstrap without a GPU. |
| `results/modal/` | F3 and F4 result files (those two ran on Modal and are not in `all-results.json`). |
| `results/calibration/` | Gradient-balanced loss weights (`scripts/calibrate_loss_weights.py`). |
| `results/training-curves/` | Loss curves (CSV per run, plus a combined plot) for the poster runs: E3, E9, H1, H1s2, H5, D2, H8. |
| `results/analysis/` | D1 report, diffusion-redraw pilot scores, train-vs-test drawing statistics. |

Regenerate the generated files with `python -m scripts.export_results` (needs access to the training machines).
Checkpoints, training curves, rendered images and datasets are not in the repository.

## Code

| Path | What it does |
|---|---|
| `sketch_depth/train.py` | Training loop and config defaults. Every config key is listed there. |
| `sketch_depth/model.py` | VGGT loading, trainable-parameter selection, all losses (`geometry_loss` and the auxiliary terms). |
| `sketch_depth/data.py` | Dataset loaders and the mixed-source sampler; applies augmentations. |
| `sketch_depth/augment.py` | Training augmentations: strokes, homography, hatching, novice marks, ink tone. |
| `sketch_depth/design_sketch.py` | Procedural design-sketch generator (feature lines + construction lines). |
| `sketch_depth/cad2sketch.py`, `differsketching.py`, `opensketch.py` | Dataset-specific loading and protocols. |
| `sketch_depth/shape_metrics.py`, `evaluate.py` | Metrics and in-domain evaluation. |
| `scripts/run_ds.sh` | Train one arm, then score it on DifferSketching. `scripts/aws/run_e.sh` also runs in-domain and OpenSketch. |
| `scripts/aws/`, `scripts/adroit/`, `scripts/ionic/`, `scripts/modal/` | Launchers for each machine or cluster. |
| `scripts/render/`, `scripts/abo/` | Blender renders of meshes (fixed and varied FOV) into the G-Objaverse layout. |
| `scripts/prepare_*.py` | Build frozen dataset versions and drawing caches. |
| `scripts/analysis/` | One-off analyses: cue coverage, line consistency (D1), diffusion-redraw pilot. |
| `scripts/domain_viewer.py`, `scripts/augment_viewer.py` | Build local HTML pages of training vs test drawings and of each augmentation. |
| `scripts/pull_snapshots.py`, `export_results.py`, `wandb_sync.py`, `dedupe_arms.py` | Collect snapshots and results from the training machines. |
| `tests/` | `pytest tests -q` (86 tests; no GPU or dataset needed for most). |

## Data

`data/datasets/<version>/{objects.csv, version.json}` are small frozen manifests (object ids, splits, views) and are
committed. Pixels, meshes and depth are not: they are downloaded or rendered by the `scripts/prepare_*.py`,
`scripts/render/` and `scripts/abo/` pipelines described in `docs/pipeline.md` and `docs/sketch-data-plan.md`.
DifferSketching's ABO models are excluded from the ABO training version (`scripts/abo/make_version.py`).

## To add an experiment

1. Copy the closest `configs/sketchdata/<ID>.json`, change `runs` to `runs/sketchdata/<NEW>` and the keys under test.
2. Run `bash scripts/run_ds.sh <NEW>` on a machine with the data. It resumes if interrupted.
3. Compare with its baseline using `scripts/bootstrap_vs_baseline.py`, and with two seeds if the gap is under about
   1 ordering point.
4. Add the row to the results file and this index.
