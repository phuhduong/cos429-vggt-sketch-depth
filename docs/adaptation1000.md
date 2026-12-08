# 1,000-object adaptation experiment

This expands the previous adaptation experiment to **1,000 distinct training
objects**, retaining its original 20 training objects and adding 980 from the
same G-Objaverse Daily-Used catalog. The original 20 validation and 210
evaluation objects remain separate and unchanged. The dataset is a versioned
continuation of the small pilot, not a newly randomized 70/10/20 split.

The model starts again from pretrained VGGT. Five epochs, single-view input,
518px, float32 on local MPS, depth head only, lr 1e-5, AdamW weight decay .01,
gradient clipping 1, batch size 1. One of four prepared views is selected per
object per epoch with the same deterministic sampling rule as the small run.
Only CPU thread counts and progress/checkpoint frequency change for execution
efficiency; input processing and model/loss definitions are preserved.

Five epochs now mean **5,000 updates**, compared with 100 previously. This
therefore changes both data diversity and optimization budget. It is not an
equal-update ablation. The fixed last checkpoint is reported regardless of
validation performance. These are previously inspected exploratory evaluation
objects, not an untouched final test.

## Run or recover

```bash
.venv/bin/python scripts/run_adaptation1000.py
```

This one-shot job prepares the immutable dataset, trains, evaluates the same
210 synthetic objects, runs the 105-pair OpenSketch benchmark with the adapted
checkpoint, compares results, and generates/renders the PDF. It does not create
a recurring automation or spend AWS credits. On macOS it prevents idle system
sleep while the job process runs; the inhibition ends with that process.

Data downloads and preparation are resumable, including per-object exclusion
records. Selection follows a frozen seeded order, never model performance.
Training saves periodic state every 250 steps at optimizer boundaries and at
epoch boundaries. Relaunching the command recovers the most recent matching
checkpoint. Do not launch a second copy while the original is still running.

For an individual stage:

```bash
.venv/bin/python scripts/prepare_adaptation1000.py
.venv/bin/python -m scripts.pilot_adaptation \
  --config configs/shape-adaptation-1000.json \
  --out runs/shape-adaptation-1000
```

## State and artifacts

- Job status: `runs/shape-adaptation-1000/job.json`.
- Data progress: `data/adaptation1000-preparation/progress.json`.
- Frozen objects/splits: `data/datasets/shape-adaptation-1000-v1/objects.csv`.
- Run folders: `runs/shape-adaptation-1000/<UTC>_depth_<parameter-hash>/`.
- Training progress and metrics: `progress.json` and `metrics.jsonl` in that run.
- Periodic recovery checkpoint: `latest.pt`; fixed final checkpoint: `last.pt`.
- Selected run: `runs/shape-adaptation-1000/selected-run.json`.
- Synthetic evaluation: `runs/shape-adaptation-1000/results.json`.
- Human-drawing evaluation: `runs/opensketch-adapted1000-v1/results.json`.
- Matched comparison and checks: `runs/shape-adaptation-1000/comparison.json`.
- PDF: `output/pdf/vggt-1000-object-adaptation-report.pdf`.

W&B runs offline. After configuring your own account, upload intentionally with
`wandb sync <run>/wandb/offline-run-*`. No cloud upload is performed by this job.

The 18-test suite includes an interruption/resume regression that checks exact
agreement of final model state against an uninterrupted deterministic fixture.
The final comparison verifies 1,000/20/210 object counts, nesting/disjointness,
identical evaluation objects across all three models, 5,000 completed steps,
and unchanged non-depth model state. It refuses incomplete comparisons.

The generated PDF must be visually reviewed after the job completes. Synthetic
metrics retain reference-median scaling and oracle-intrinsics normal estimation;
OpenSketch scores retain the sparse camera-consensus landmark protocol and its
visibility limitations described in `shape-audit.md`.
