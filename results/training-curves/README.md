# Training curves

Loss curves for the runs shown on the poster, taken from each run's `metrics.jsonl` on the training machine
(the same file the W&B mirror reads; W&B itself is out of date for the H and D runs).

| File | Contents |
|---|---|
| `<ID>.csv` | One row per 100 updates, each value the mean over those 100 updates: `loss` (total), `loss_conf_depth` (confidence-weighted depth term, can be negative), `loss_reg_depth` (depth regression), `loss_grad_depth` (depth gradient), `loss_line` (line-consistency loss; D2 and H8 only), `grad_norm`. |
| `<ID>-validation.csv` | The in-domain validation score logged at the end of each epoch (lower is better). |
| `training-losses.png`, `.pdf` | The three loss terms for all seven runs, smoothed to a 1,000-update mean. |

Runs: E3 (baseline), E9 (three-source mix), H1 and H1s2 (mix + four augmentations, two seeds), H5 (varied FOV +
augmentations), D2 (H1 + line loss), H8 (combined). See `INDEX.md` for what each ID is.

Loss levels are not comparable across runs: each run trains on different data and augmentation, so a lower training
loss does not mean a better model. Compare runs with the DifferSketching scores in `results/sketchdata.md`.
