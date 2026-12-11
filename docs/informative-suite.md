# Informative Drawings representation and learning-rate ablation

Seven primary arms: one pretrained VGGT baseline on the original 250-object pilot (1–4 views), and six independent adaptations (depth-only / point-only × learning rates 1e-5, 5e-5, 1e-4). Every adapted arm uses the existing 500 training objects, 20 validation objects and 210 test objects, with one training view and one/two evaluation views. The original 250-object pilot includes 20 training and 20 validation objects; therefore all adapted/pretrained comparisons are restricted to the matched 210 test objects. These reused evaluation objects are exploratory, not an untouched confirmatory test set.

The author-demo default style-1 Informative Drawings generator is frozen. Official source commit 2349aee4daf7cb01d8de645b0bbb4f4392fd1395 and checkpoint provenance/checksums are saved locally. It consumes original white-composited 512px RGB only, without depth, normals, masks, camera inputs, crop or flip. Its 512px output is rounded to uint8 and resized to 518px using the same spatial resize convention as RGB. Cached generated images, their source RGB hashes and generator provenance are bound to immutable child dataset versions. Geometry labels and camera intrinsics retain the existing pipeline. Generation device is recorded per image; the initial 40-image CPU preview is reused and remaining generation runs on MPS. Cache files are identical across all downstream arms.

Five epochs, 2,500 updates, AdamW, weight decay 0.01, batch size one, gradient clipping norm 1, seed 20261207, fixed learning rates, existing depth-gradient / point-normal losses. Every run starts from the same pretrained VGGT. Only the selected head changes; backbone, cameras and the other head stay frozen. W&B stays offline. Training checkpoints resume at optimizer boundaries. All six arms finish training before LR selection, which uses the lowest final-epoch validation score separately for depth and point; exact ties choose the lower LR. Report final checkpoints for all rates, not the validation-best epoch checkpoint. Test results do not choose LR.

If a higher LR wins validation, run a matching Canny control for that head and LR (at most two additional training runs). Reuse existing Canny 1e-5 controls. This prevents attributing a learning-rate improvement entirely to the drawing generator. Human OpenSketch evaluation is repeated for adapted models using the existing exploratory sparse-landmark protocol; it is distinct from dense synthetic evaluation.

Run serially on the local Mac:

```sh
.venv/bin/python -m scripts.run_informative_suite
```

The queue waits for the older geometry suite's lock, holds that lock throughout its own work, and has its own duplicate-run lock. It never launches parallel GPU models. `runs/informative-suite/job.json` records active stage and failure details; per-stage logs are alongside it. Restarting the same command resumes cached drawings, checkpoints and per-object evaluations. A failed stage stops the queue rather than silently declaring completion.

`output/informative-suite/results.html` and `tables.json` are regenerated after completed stages. Tables separate experiment status, validation LR selection, the full 250-object pretrained benchmark, the matched 210-object comparison, paired object-bootstrap intervals, both scale-calibration protocols, cross-view errors and human transfer. They report valid counts/failures and min/median/mean/max, without treating failures as zero. Boxplots show 1.5-IQR whiskers and outliers. Worst cross-view overlays are saved under each arm's `overlays` directory. Render units are not verified meters and reference-calibrated performance does not establish unaided metric scale recovery.
