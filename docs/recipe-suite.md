# Small-data fine-tuning recipe ablations

Six new Informative Drawings runs: depth-only and point-only, each with (1) warmup/cosine scheduling, (2) confidence loss removed, and (3) both changes. The previous fixed-1e-5, confidence-enabled runs are reused as controls, giving a 2×2 schedule/confidence comparison for each head. Every new run starts independently from pretrained VGGT.

Exact same frozen dataset and images: `shape-adaptation-500-v1-informative-style1`, 500 training / 20 validation / 210 evaluation objects. Five epochs, 2,500 updates, batch size one, seed 20261207, one training view, one/two evaluation views. Optimizer remains AdamW with weight decay .01 and gradient clipping 1. Backbone, cameras and the unselected head are frozen. Report final checkpoints, not best validation checkpoints. The already-inspected evaluation sets are exploratory.

Schedule: fixed rate 1e-5 for the confidence-only ablation. Scheduled arms linearly warm up from 1e-8 to peak 1e-5 during the first 125 updates (5%), then cosine-decay to 1e-8 over the remaining 2375 updates. The schedule is indexed by optimizer updates; its horizon is part of the checkpoint signature, so it resumes exactly and cannot silently change with a new epoch budget. This is an adaptation of the published small-data guidance, not a claim to reproduce another paper's full training setup.

Loss switch: exclude `loss_conf_depth` / `loss_conf_point` from the optimized sum. Retain the official unweighted regression and multiscale spatial terms, 98% quantile handling, and all other weights. The confidence branch is still computed for logging but has no direct confidence-loss supervision. It is not a calibrated confidence model; shared decoder updates and AdamW can still change its outputs. No joint consistency term or backbone unfreezing is added.

The queue holds the prior queues' file locks and runs one GPU process at a time. Failures are recorded per arm; other arms continue, and the suite cannot claim completion with failures. Restarting resumes saved optimizer boundaries and cached evaluations.

```sh
.venv/bin/python -m scripts.run_recipe_suite
```

Status: `runs/recipe-suite/job.json`. Logs: `runs/recipe-suite/*.log`. Report: `output/recipe-suite/results.html`, with machine-readable `tables.json`. Reports compare new arms with existing controls using paired object metrics, normals, ordering, both scale protocols, cross-view reprojection, and human-sketch transfer. Human sketches retain the established sparse-landmark protocol. Boxplots and worst cross-view projections are included as evaluations finish. W&B remains offline.

Motivation: the VGGT-Ω authors recommend a complete warmup/cosine cycle and initially removing confidence loss for small-domain reconstruction fine-tuning: https://vggt-omega.github.io/assets/paper/preview_v3.pdf#page=13
