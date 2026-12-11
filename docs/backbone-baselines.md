# Conventional-backbone depth baselines on sketches

Independent of the VGGT experiments: nothing here loads, trains or modifies VGGT.
Question: can conventional pretrained vision backbones learn to predict depth from
sketches, and how much does pretraining matter? Implementation generated with AI assistance.

## Models

| Config | Backbone | Init | Backbone trained? | Spatial features |
|---|---|---|---|---|
| `configs/backbones/vgg16_pretrained.json` | torchvision VGG-16 `features[:30]` (conv5_3) | ImageNet (`VGG16_Weights.IMAGENET1K_V1`) | yes | 512 ch, stride 16 |
| `configs/backbones/vgg16_random.json` | same | random (`weights=None`) | yes | 512 ch, stride 16 |
| `configs/backbones/resnet50_pretrained.json` | torchvision ResNet-50 through `layer4` | ImageNet (`ResNet50_Weights.IMAGENET1K_V2`) | yes | 2048 ch, stride 32 |
| `configs/backbones/dinov2_vits14_frozen.json` | `torch.hub facebookresearch/dinov2 dinov2_vits14` patch tokens | official DINOv2 | **no (frozen, decoder only)** | 384 ch, stride 14 |

Classification heads are dropped. Every model uses the same decoder
(`sketch_depth/depth_decoder.py`): 1x1 conv to 256 channels, three (bilinear x2 + 3x3 conv +
ReLU) blocks to 128/64/32 channels, 1x1 conv, `exp` activation (positive depth, like VGGT's
depth head), bilinear resize to the input size. Only the first 1x1 projection depends on the
backbone's channel count. The two VGG runs differ only in initialization: same config,
learning rate, schedule, seed and data order.

Documented asymmetry: the DINOv2 backbone is frozen to keep the run inexpensive; VGG and
ResNet are trained end-to-end. Trainable parameter counts are written to `run.json` and the
report table.

## Data and conventions

- Dataset version `data/datasets/shape-adaptation-500-v1` (500 train / 20 validation / 210
  test objects, object-disjoint, views `00000;00003;00001;00002`). Training samples one of
  the four views per object per epoch (same seeded rule as the VGGT runs); validation and
  test use view `00000`.
- Inputs are Informative Drawings sketches read by
  `SketchDataset(input_mode="prerendered", sketch_dir=...)` from
  `data/sketches/informative-drawings-v1/<source_id>/<view>.png`. Each PNG's sha256 is
  folded into the run's asset hash. The default loader path (`input_mode="canny"`) is unchanged.
- The sketches are rendered with `scripts/generate_informative_drawings.py` from the official
  pretrained generator (`vendor/informative-drawings` at commit `2349aee4`, weights from the
  README's Google Drive `model.zip`). Recipe, written to `recipe.json` next to the sketches:
  `contour_style` checkpoint (`netG_A_latest.pth`, sha256 `e8b6ec6d…`), `Generator(3, 1, 3)`,
  input = RGB render composited on white and bicubic-resized to 512 px, single-channel
  sigmoid output saved as 8-bit PNG. `contour_style` was chosen because its 512 px output
  gives clean closed strokes without wood-texture lines (anime_style) or the 256 px
  blobbiness, and because `opensketch_style` was trained with OpenSketch drawings as its
  style set. Rendering all 2,920 views takes about 15 minutes on Apple MPS or an hour on CPU.
  A different style or size must go to a new `--out` folder; the script refuses to mix recipes.
- Targets: the loader's scene-normalized depth (`depths`) and foreground mask, exactly as
  in the VGGT depth runs. Loss: masked L1 plus 0.5 x multi-scale adjacent-pixel gradient L1
  (`sketch_depth/depth_decoder.py::depth_loss`), the regression + gradient structure of the
  official depth objective without its confidence term.
- Training: AdamW, lr 1e-4, weight decay 0.01, cosine schedule, batch 8, 10 epochs
  (one object per sample, one of its four views drawn per epoch: 63 steps per epoch, 630 updates in total; the four sketches of an object are all seen over training), bf16 autocast on CUDA, gradient clip 1.0, seed 20261207.
  `best.pt` is selected by equal-object mean reference-median AbsRel on the 20 validation
  objects (view 00000); `last.pt` resumes. Test and OpenSketch never select checkpoints.

## Commands

```bash
pytest -q tests/test_backbones.py tests/test_prerendered_input.py      # CPU, synthetic fixtures
DINOV2_TEST=1 pytest -q tests/test_backbones.py -k dinov2               # needs network (torch.hub)

# data: raw renders (public, ~3 GB, resumable) then sketches (~15 min on MPS/GPU)
sketch-depth prepare data/datasets/shape-adaptation-500-v1 --fetch
python scripts/generate_informative_drawings.py --style contour_style --size 512 --device auto
python scripts/fetch_opensketch.py && python scripts/benchmark_opensketch.py --prepare-only

# smoke tests on real data before any full run (separate runs root; no validation)
python scripts/train_backbone.py --config configs/backbones/vgg16_random.json --overfit 4 --steps 30 --runs runs/backbones-smoke
python scripts/eval_backbone.py --checkpoint runs/backbones-smoke/<run>/last.pt --limit 3

# full runs (one GPU each; ~10-25 min per model on an A10G)
for c in vgg16_pretrained vgg16_random resnet50_pretrained dinov2_vits14_frozen; do
  python scripts/train_backbone.py --config configs/backbones/$c.json; done

# evaluation: shape metrics on the 210 test objects, then human drawings
for r in runs/backbones/*/; do
  python scripts/eval_backbone.py --checkpoint $r/best.pt
  python scripts/benchmark_opensketch.py --backbone-checkpoint $r/best.pt --device cuda --out $r/opensketch; done
python scripts/report_backbones.py --runs runs/backbones --out output/backbones
```

`scripts/train_backbone.py --input-mode canny` switches the input domain for a labelled
fallback or control; the report table shows the input mode of every run.

## Evaluation

`scripts/eval_backbone.py` reuses `sketch_depth/shape_metrics.py` unchanged: depth-order
accuracy on 20,000 deterministic reference pixel pairs per object, AbsRel after
reference-median scale alignment, and surface-normal angular error from predicted depth
lifted with **reference intrinsics** (the same oracle-camera protocol as the VGGT shape
audit). A flat GT-median plane is scored with the identical protocol as the baseline row,
and paired object-bootstrap intervals (2,000 draws) are reported against it. Outputs are
resumable per object under `<run>/eval/`.

`scripts/benchmark_opensketch.py --backbone-checkpoint` scores first-view landmark depth
ordering on the frozen 105-drawing protocol (single view, depth only; the VGGT path is
unchanged). Sparse fitted-camera landmarks are not dense depth truth; see
`docs/shape-audit.md` for the protocol's limitations.

`scripts/report_backbones.py` writes `tables.md/csv`, `learning-curves.png` (training loss
and validation AbsRel per model) and `qualitative-grid.png` (six test objects sampled with
seed 429, never hand-picked: sketch, reference depth, each model's median-aligned prediction
on a shared colour range).

## Limits

The 210 test objects were previously inspected during the VGGT suite, so they are a
development set. One seed per model and no hyper-parameter sweeps. Scale-aligned errors are
not unaided metric depth. Results depend on the Informative Drawings style checkpoint used
to render the training sketches; if it is the `opensketch_style` model, OpenSketch drawings
were part of its style-training data and the OpenSketch numbers carry a style-leakage caveat.

## Before vs after post-training

`scripts/save_initial_checkpoint.py` writes the step-0 model of a config (configured backbone
weights + randomly initialised decoder, training seed) so that `eval_backbone.py` and
`benchmark_opensketch.py` can score it exactly like a trained checkpoint. `scripts/run_before_after_local.sh`
does this for all four configs into `runs/backbones-init/`, and `scripts/report_before_after.py`
writes `output/backbones/before-after.{md,json,png}`: test and OpenSketch accuracy before → after,
plus validation ordering accuracy per epoch with epoch 0 = untrained.
