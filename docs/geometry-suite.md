# Ten-condition exploratory geometry suite

The suite contains four pretrained diagnostics and six adaptation conditions, as requested. It reuses the running 1,000-object experiment instead of starting another copy. All new adaptation runs use 500 distinct objects; these are nested within the 1,000-object training set. The 20 validation and 210 evaluation objects are unchanged and object-disjoint from training.

1. **E01 appearance:** matched RGB versus synthetic-sketch shape, depth ordering, and surface normals.
2. **E02 view count:** the same inputs with one, two, three, and four nested views.
3. **E03 camera interventions:** cross-view projection with predicted cameras, reference intrinsics, reference relative pose, and both reference camera components.
4. **E04 independent geometry agreement:** point-head versus depth-head shape, point-to-camera self projection, and independent point-map cross-view projection.
5. **E05 depth500:** depth head only; 500 objects; one view.
6. **E06 depth1000:** depth head only; 1,000 objects; one view; reuse the already running job.
7. **E07 point500:** point head only; 500 objects; one view.
8. **E08 joint500:** both dense heads; 500 objects; one view.
9. **E09 camera500:** camera head only; 500 objects; two reference-consistent views.
10. **E10 joint500_consistency:** both dense heads; 500 objects; one view; additional depth/point consistency loss with weight 1.

## Diagnostic-informed revision

`runs/geometry-suite/plan-v1.json` preserves the original plan. Version 2 in `plan.json` substitutes E09 camera adaptation for the originally proposed mixed-view joint arm. This change was made after E03 diagnostics, before any new 500-object adaptation began. In the 210-object diagnostic, the mean per-object median cross-view error was 64.19 px for two-view sketches, compared with 14.33 px for RGB. Reference cameras reduced sketch error to 13.51 px. The revision tests a specific observed failure. This is exploratory use of an already inspected evaluation set, not a preregistered confirmatory comparison.

## Training and measurement

Every adaptation starts from the same pinned pretrained model, uses five epochs, learning rate 1e-5, batch size one, seed 20261207, and reports the fixed last checkpoint. No test score or validation score chooses the reported checkpoint. Backbone weights remain frozen. The camera arm uses upstream camera loss, with reference extrinsics expressed relative to the first camera and translations divided by the same scene normalization as depth and points. The consistency arm penalizes the foreground L2 distance between independent point predictions and depth lifted with reference intrinsics. Reference labels are training supervision; inference receives only images.

Depth/point evaluation uses both heads and one/two views for all six adapted models, including unchanged heads. Pretrained diagnostics retain one through four views. Reference-median and known-distance calibration are both recorded. G-Objaverse distances are rendering units, not verified meters. Scale-calibrated scores are not evidence of unaided metric scale recovery.

The cross-view test projects A geometry into B, with visibility selected using reference geometry only. Invalid/behind-camera predictions receive one image-diagonal penalty; finite out-of-image errors are not clipped. Original target RGB images show green reference correspondences, red predicted projections and connecting error vectors. Error is scored at 518 pixels; plotted coordinates are mapped back to the original image size. Same-view depth lift/reprojection is an identity and is not treated as geometric success.

E09 should leave raw depth and point predictions unchanged. It is evaluated primarily by native reprojection and camera errors. Other head-only arms cannot change camera parameters; their reference-camera diagnostic distinguishes shape improvement from persistent camera errors.

Symmetry and missing appearance cues can make reference poses ambiguous from sketches. The camera intervention identifies an error source under the dataset's correspondence convention; it does not prove that every labeled pose is recoverable from the inputs.

Human transfer repeats the frozen OpenSketch protocol on 105 paired drawings / 12 designs, reporting both heads at one and two views. Sparse fitted-camera landmark labels are not exact dense depth. Human and synthetic percentages are different tasks.

## Queue and resume

From the repository root:

```sh
.venv/bin/python -m scripts.run_geometry_suite
```

The queue waits for the existing 1,000-object orchestrator to finish, then evaluates that checkpoint for E06, then runs E05, E07, E08, E09 and E10 serially. A file lock prevents two suite queues. On macOS it holds a `caffeinate` assertion while running. It does not launch parallel GPU models. W&B remains offline; metrics and optimizer checkpoints are saved locally, with periodic checkpointing every 250 updates. Restarting resumes completed work and saved optimizer boundaries. Do not launch a separate MPS model concurrently with this queue.

Status and logs:

- `runs/geometry-suite/job.json`: queue PID, active stage, completed stages and failures.
- `runs/geometry-suite/queue.log`: top-level queue output.
- `runs/geometry-suite/eXX_train_evaluate.log`: each arm's training/evaluation output.
- Each timestamped training directory contains `progress.json`, `metrics.jsonl`, `run.json` and checkpoints.
- Each arm contains `selected-run.json`, `evaluation-protocol.json`, per-object evaluation records, first-view prediction arrays and worst projection overlays.
- `weight-verification.json` checks update budget, changes in the selected heads, and exact equality of all frozen tensors.

Individual failures are recorded and the queue continues to other arms. A failed arm is not a successful experiment. A complete report requires all six evaluations, human evaluations and weight checks to pass. The queue renders the report for visual review; rendering alone does not certify visual quality.

## Reports

The report builder uses completed measurements only. While training remains pending it produces `output/pdf/vggt-geometry-diagnostics-interim.pdf`; once the full suite passes it produces `output/pdf/vggt-ten-experiment-report.pdf`. The earlier 1,000-object orchestrator also produces its separate adaptation report.

```sh
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/report_geometry_suite.py figures
# Use the bundled ReportLab Python runtime for the next step.
/Users/shreyasgarimella/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/report_geometry_suite.py pdf
```

The JSON report includes min/median/mean/max errors, paired object-bootstrap intervals, failure counts, both scale protocols, and human drawing results. Boxplots use 1.5-IQR whiskers with outliers shown. Worst projection figures are ranked by per-object median native cross-view error. The best reference-camera intervention example is explicitly labeled as such.

Five epochs give 2,500 updates for 500 objects versus 5,000 for 1,000. Thus training size and update budget are coupled. There is one seed, and no multiple-testing correction; this suite identifies mechanisms and promising adaptations rather than establishing a final generalization claim.
