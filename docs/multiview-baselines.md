# Multi-POV (multi-view) sketch depth with conventional backbones

Extension of [backbone-baselines.md](backbone-baselines.md): the same object is given to a
model as 1, 2 or 4 Informative-Drawings sketches from different camera positions, in the
spirit of the VGGT pipeline (which consumes image sequences), without touching VGGT. All
code is additive: `sketch_depth/multiview.py`, `sketch_depth/multiview_train.py`,
`scripts/{train_multiview,eval_multiview,report_multiview,report_multiview_pdf}.py`,
`scripts/run_multiview_local.sh`, `configs/multiview/`, `tests/test_multiview.py`.

## How multiple images are handled, per model

**Independent mode (all four trained single-view models).** The backbone + decoder from
`runs/backbones` is applied to each sketch separately. The views never see each other; this
is the lower bound a multi-view method must beat. Per-view metrics are the usual ones, and we
additionally measure whether the independent predictions happen to agree across views.

**Fused mode (`MultiViewDepthNet`, trained for VGG-16 ImageNet and frozen DINOv2 ViT-S/14).**

1. *Shared per-view encoder.* Every view goes through the same backbone, exactly as in the
   single-view model: VGG-16 `features[:30]` (512 channels, stride 16, trained end-to-end) or
   DINOv2 ViT-S/14 patch tokens (384 channels, stride 14, frozen). Nothing in the backbone
   knows about other views.
2. *Tokens.* A 1x1 convolution projects each view's feature map to 256 channels; the map is
   flattened into tokens, a fixed 2-D sine/cosine position embedding is added, and a learned
   *reference-view* embedding is added to view 0's tokens (all other views get a second
   learned embedding). This mirrors VGGT's convention that the first frame defines the
   reference camera; it lets the model know which view the shared scale is anchored to.
3. *Alternating attention (the VGGT recipe, miniature).* Two layers, each consisting of a
   *frame* transformer block, where tokens attend only within their own view, followed by a
   *global* block, where tokens of all views of the object attend to each other. 4 heads,
   width 256, MLP 1024, pre-norm, GELU; 3.29 M parameters. With a single view the global
   block degenerates to a second frame block, so the same weights serve 1, 2 or 4 views.
4. *Shared decoder.* The fused 256-channel token grid of each view is reshaped back to a map
   and passed through the same small convolutional depth decoder used by the single-view
   models (three upsample + conv stages, exp output), producing one depth map per view.

Training mirrors the single-view runs (same data, loss, optimizer, lr, seed) except that
every epoch interleaves 1-view batches (8 objects) and 2-view batches (4 objects, legal pairs
from the dataset's reprojection checks), so each optimizer step sees 8 images and the model
learns both regimes. 6 epochs = 1,128 steps = 9,024 image-views (single-view models: 630
steps = 5,040 image-views). Selection: AbsRel of view 0 under 2-view input on the 20
validation objects. 4-view input is never seen in training; it tests extrapolation of the
attention to longer sequences, as VGGT is also evaluated on more views than it saw per batch.

## Evaluation

`scripts/eval_multiview.py --checkpoint <best.pt> --views {1,2,4}` loads either checkpoint
kind (independent vs fused is detected automatically). Per view: the existing shape metrics
(20k-pair ordering accuracy, reference-median AbsRel, normal error). Across views: each
view's predicted depth is median-scaled, unprojected with the reference intrinsics, warped
to another view with the ground-truth cameras, and compared with the prediction there using
the repository's `reprojection_check` (occluded pixels excluded). Two scale conventions are
reported: *shared* (one scale from view 0 for all views; checks that the model predicts a
common scale across views, which the scene-normalized targets make possible) and *per-view*
(each view aligned to its own GT; checks shape agreement only). The same check on the
reference depths gives the ceiling the renderer's cameras allow.

OpenSketch is single-drawing by construction (different artists per drawing), so it is not
part of the multi-view evaluation.

## Commands

```bash
zsh scripts/run_multiview_local.sh independent   # 2- and 4-view eval of runs/backbones/*/best.pt
zsh scripts/run_multiview_local.sh fused         # train configs/multiview/*.json, eval at 1/2/4 views
python scripts/report_multiview.py               # output/multiview/{tables.md,summary.json,multiview.png}
python scripts/report_multiview_pdf.py           # output/multiview/multiview-results.pdf
```

## Does the fused model use the other view?

`scripts/ablate_second_view.py <best.pt>` re-scores view 0 of the 210 test objects with the second
input replaced by nothing, a wrong object's sketch, a copy of view 0, or a blank image
(`output/multiview/second-view-ablation.json`). For fused DINOv2 the real pair gives 72.3%
ordering accuracy, view 0 alone 71.2%, a wrong object 70.9%, a copy 71.2%, blank 71.6%; fused
VGG-16: 65.9 / 64.9 / 64.8 / 64.9 / 64.2. The real second view is the best input and a wrong
object's sketch hurts, so the fusion reads the other view, but the learned reliance is about one
point. The small multi-view gain is a property of the trained model, not of the evaluation.

## Limits

Cameras are only used for the consistency *metric*, never as model input, so the fused model
must infer cross-view correspondence from the sketches alone. The fusion has one
configuration and one seed; the single-view and fused models differ in budget (above) and in
parameter count (fusion adds 3.3 M). Normals and AbsRel remain oracle-scaled diagnostics on
synthetic sketches of a development test set.
