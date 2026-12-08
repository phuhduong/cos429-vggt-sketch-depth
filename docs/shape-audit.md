# Shape diagnostics and human-drawing pilot

This is an exploratory follow-up to the 250-object pretrained VGGT pilot, not
a final blind test. Raw baseline predictions are preserved. The PDF is an
AI-generated experiment record, not student-authored course-report prose.

## Re-score saved synthetic predictions

```bash
.venv/bin/python scripts/analyze_shape.py
.venv/bin/python scripts/report_shape_audit.py figures
```

Input: `runs/mps-pilot250-v1/{rgb,sketch}/outputs/*.npz` and the original
G-Objaverse index/camera files. Output: `runs/shape-audit-v1/`.
No model inference or optimization occurs in this step.

The immutable source dataset remains `pilot250-eval-v1`. All 250 objects, both
heads, and eight input conditions are scored. A flat reference-median plane
adds 250 diagnostic baseline rows. Masks and reference arrays must match
across conditions. Missing files are errors; invalid predictions are reported.

- Depth MAE / visible reference bounding-box diagonal: scale-aligned depth
  error relative to visible object size, not full-mesh size or camera distance.
- Depth-relief RMSE: median-centered, scale-aligned depth residual divided by
  reference foreground depth p95-p5. No affine depth fit is performed.
- Depth variation ratio: predicted / reference p95-p5 depth ranges after
  median scale alignment. Below one indicates reduced depth variation.
- Surface-normal error: signed-orientation angular difference from reference
  depth-derived normals, using a 5x5 central stencil. Stencils crossing the
  foreground silhouette or reference depth jumps greater than 5% of visible
  object diagonal are excluded using reference data only. Depth-head normals
  use **reference intrinsics**, an oracle-camera shape diagnostic. Point-head
  normals use raw predicted XYZ. Degenerate predicted normals count as 180
  degrees. Report normal-pixel counts; some thin objects have few valid stencils.
- Depth ordering: draw 20,000 deterministic foreground pixel pairs per object
  with replacement; retain reference depth gaps exceeding 1% of visible
  diagonal. Use identical pairs for all inputs/heads. Ties are incorrect.

Aggregate objects equally. Paired bootstrap intervals resample objects, not
pixels, and are exploratory (2,000 draws, no multiple-testing correction).
The normal reference is a finite-difference approximation of resized depth,
not original mesh normals. Neither these metrics nor the original AbsRel
measure unseen surfaces, complete meshes, or unaided metric scale.

## OpenSketch baseline

Public sources:
- https://repo-sam.inria.fr/d3/OpenSketch/Data/sketches/downloads.html
- https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html

Downloaded archives and SHA-256 hashes are indexed in
`data/opensketch/downloads.json`. Raw files are under `data/opensketch/raw/`.
Use `scripts/fetch_opensketch.py` on a new host to download and safely extract
the four archives. No credentials are required.

```bash
.venv/bin/python scripts/fetch_opensketch.py
.venv/bin/python scripts/benchmark_opensketch.py --prepare-only
.venv/bin/python scripts/benchmark_opensketch.py --device mps
.venv/bin/python scripts/analyze_opensketch.py
```

Use `--device cuda` on AWS/Adroit, or `--weights /path/to/full-checkpoint.pt
--out runs/opensketch-adapted-v1` for a fine-tuned model. An output directory
cannot resume with a changed run signature. Protocol preparation occurs before
inference and fails if an existing protocol would change.

The first-view concept drawing A is evaluated alone and with the same artist's
second-view concept drawing B. There are 105 eligible drawing pairs covering
12 object designs. Two other A drawings lack B and are explicitly excluded.
All 13,917 eligible landmark pairs are frozen before inference. Camera depth is
the dot product along the camera's forward axis; it is checked against the
published view matrix. Both restricted and general camera fits must agree on
the ordering and show a depth gap >=1% of median valid landmark depth.

The model receives resized drawings only. It never receives landmarks or
reference cameras. Bilinear predictions at A's annotated landmarks determine
ordering; ties and invalid predictions count as wrong. Average drawings within
each object, then average the 12 objects. Do not treat 13,917 correlated pairs
as independent observations. Coordinates are interpreted as zero-based pixels
with pixel-center-preserving resizing; overlays verify spatial alignment.

Reference limitations: camera fits are estimates; annotations may refer to
construction lines or occluded design landmarks, unlike a dense visible-surface
depth map. This is sparse annotated-design ordering, not dense depth truth.
Human and synthetic accuracy values are therefore not directly comparable.
No matched RGB baseline or full mesh accuracy is claimed for OpenSketch.

## Fixed-budget adaptation pilot

`configs/shape-adaptation-pilot.json` uses an immutable new dataset version:
20 training / 20 validation / 210 evaluation objects, shuffled with seed
20261207 independently of prediction errors. It leaves earlier dataset CSVs
unchanged. The split deliberately prioritizes a small training experiment;
it is not the default 70/10/20 split used for a later full study.

```bash
.venv/bin/python -m scripts.pilot_adaptation
.venv/bin/python scripts/check_adaptation_weights.py
.venv/bin/python scripts/validate_shape_audit.py
```

Five epochs, single-view sketches, all depth-head parameters trainable,
backbone/camera/point heads frozen, official depth loss, lr 1e-5. Evaluate the
**last checkpoint** regardless of validation results. Validation statistics
are recorded but do not select the reported checkpoint. W&B is offline;
use `wandb sync runs/shape-adaptation/<run>/wandb/offline-run-*` after configuring
your own W&B account if you want to upload the run later.

The saved pretrained scores and adapted predictions are compared only on the
210 objects excluded from training and validation. All were already present
in the baseline pilot, so these are exploratory results. Do not select further
hyperparameters using them and then claim an untouched test result.

## Report and checks

Generate figures using the project environment. Generate the PDF with a Python
environment containing ReportLab and Pillow:

```bash
python scripts/report_shape_audit.py pdf
.venv/bin/python -m pytest -q
```

The PDF is `output/pdf/vggt-shape-audit-report.pdf`. Render all pages with
Poppler and visually inspect the final version before sharing.

The first real-model training attempt exposed `None` entries at unused
aggregator stages, which the prior tiny fixture did not reproduce. The wrapper
now preserves those stage indices and converts only populated tensors. A
regression test covers this behavior. The failed attempt is retained in the
run directory; it performed zero optimizer steps and is not an experiment
result. Seventeen tests pass after the fix.
