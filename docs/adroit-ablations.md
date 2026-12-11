# Adroit ablation plan (Informative Drawings)

Proposed runs for the A100 cluster, ordered by priority. Everything uses Informative
Drawings style 1, starts from pretrained VGGT, uses AdamW with weight decay 0.01,
batch size one and gradient clipping 1, and reports the final checkpoint. Unless a
row says otherwise, evaluation uses the same 210 test objects (1 and 2 views),
cross-view reprojection, and the OpenSketch sparse-landmark protocol. These
evaluation objects have already been inspected, so results remain exploratory.

Cost estimate: BF16 training takes about 0.15 s per update on the A100 (timing job
3521275), so 2,500 updates take about 6 minutes. The 210-object evaluation adds
roughly 10–20 minutes. Checkpoints now store only the trained head (see
`save_weights` in `sketch_depth/train.py`); the frozen part is the pretrained
weights, checked by SHA-256 on load.

## 0. Prerequisites

| ID | What | Why |
|---|---|---|
| P1 | Finish the 20k download (login node), then submit `scripts/adroit/prepare20k.sbatch` | Freezes `shape-adaptation-20k-v1`, nested so that 500 ⊂ 1,000 ⊂ 20,000 training objects; validation and test membership are unchanged |
| P2 | Generate Informative Drawings for the new objects on the A100 | The existing drawings were made on MPS and CPU. First regenerate the existing 733 objects on CUDA and measure the uint8 pixel differences; mix devices only if the differences are negligible, otherwise regenerate everything on CUDA as a new drawing version |
| P3 | Reproduce `depth-lr1e-05` (500 objects) on Adroit | Bitwise identity is unlikely on CUDA versus MPS. Pass if the paired test deltas against the Mac run fall well inside the seed-to-seed spread measured in A1 |

## A. Robustness of what we already have

| ID | Runs | Question |
|---|---|---|
| A1 | depth and point at LR 1e-5, 500 objects, seeds 2 and 3 (4 runs) | Are the +2.1 / +1.3 point single-view ordering gains, and the +3.0° normal penalty, larger than the variation between seeds? Every current result is single-seed |
| A2 | Point-head recipe arms (schedule, no-confidence, both), if the Mac queue has not finished them | Completes the 2×2 recipe comparison for the point head. Move them here only if the Mac stalls |

## B. Data scaling (main use of the 20k set)

Nested training sets of 500, 1,000, 5,000 and 20,000 objects, depth and point heads,
LR 1e-5, seed 20261207.

| ID | Runs | Budget | Question |
|---|---|---|---|
| B1 | 4 sizes × 2 heads = 8 (the 500-object runs already exist) | Fixed 2,500 updates | Does more shape diversity help at the same compute? |
| B2 | 1,000 / 5,000 / 20,000 × 2 heads = 6 | 5 epochs (up to 100k updates, about 4.2 h at 20k objects; needs the `gpu` QoS, not `gpu-short`) | Does more data plus more compute help? Compare with B1 to separate the effect of data from that of training steps |

B2 at 20k objects is the most expensive item. Run it only if B1 shows a trend.

## C. Recipe transfer from the Canny geometry suite

The Canny suite results do not yet exist for Informative Drawings. 500 objects, LR 1e-5.

| ID | Run | Question |
|---|---|---|
| C1 | Joint depth + point | Does joint training help, as it did not with Canny? |
| C2 | Joint + depth/point consistency loss (`consistency_weight`, using the Canny value from `e10-joint500_consistency.json`) | Does coupling the heads stop the jump in point self-projection error (1.85 → about 10 px with Canny)? |
| C3 | Camera head, paired views | With Canny, rotation and focal length improved but translation and cross-view projection got worse; check whether that repeats |
| C4 | Training with mixed 1- and 2-view inputs (`views: mixed`), depth head | Current gains vanish at 2 views, and training only ever sees 1 view |

## D. Fixing the normal-error regression

Every depth-head adaptation so far improves ordering and AbsRel but makes surface
normals 2–6° worse, and worse still at higher learning rates. This is the main open
problem.

| ID | Run | Code change needed? |
|---|---|---|
| D1 | Depth head with a higher weight on the gradient (spatial) loss term | Yes: a weight on the `loss_grad_depth` term |
| D2 | Depth head with an explicit normal loss computed from depth plus reference intrinsics | Yes: a new loss term |
| D3 | Depth head with a lower LR (3e-6) | No. The LR sweep showed normals get worse as LR increases; check whether that trend continues below 1e-5 |

## E. Larger changes (only after A–D)

| ID | Run | Note |
|---|---|---|
| E1 | Unfreeze the last N aggregator blocks plus the depth head, LR about 1e-6 | Fits in 80 GB. Head-only saving then also stores those blocks (it saves whatever is trainable) |
| E2 | Mixed-style training (Canny + Informative Drawings) | Targets transfer to human sketches (OpenSketch), where all improvement intervals so far include zero |

## Suggested first batch

P1–P3 and A1 (about 5 GPU jobs), then C1–C4 and D3 (5 jobs) while P2 generates
drawings. B1 follows once the 20k drawings exist. Every job fits within
`gpu-short` except B2.
