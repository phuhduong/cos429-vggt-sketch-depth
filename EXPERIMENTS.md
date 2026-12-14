# Experiment summary

Every fine-tuning run, what it changed, and how it scored. Generated December 14 from `results/all-results.json` and
`results/differsketching-samples/`. For confidence intervals and discussion see `results/advisor-tables-2026-12-11.md`;
for where files live see `INDEX.md`.

## How to read the tables

- All runs fine-tune VGGT-1B's aggregator and depth head at learning rate 1e-6 on one sketch per update.
- Scores are the depth head at the final checkpoint.
- **Ordering, normals and AbsRel** are on held-out DifferSketching (registered human sketches of 83 objects). Ordering is
  the share of point pairs ranked correctly (higher is better); normal error and AbsRel are lower-is-better.
- **OpenSketch A / B** is ordering on freehand sketches, one view at a time. Only the earlier runs were scored on it.
- Most settings have one seed. Differences under about 1 ordering point or 2° of normals are within seed noise.

## Headline

| What | Run | Ordering | Normal error | AbsRel |
|---|---|---|---|---|
| No fine-tuning | pretrained | 72.6% | 36.8° | 3.47% |
| Baseline | E3 | 78.7% | 37.0° | 3.68% |
| Best ordering | D2 | 83.2% | 31.9° | 3.55% |
| Best surface shape | H8 | 81.8% | 29.6° | 2.89% |

- Variety helped: mixing sources (E3 → E9, +3.3 ordering points), augmentation (E3 → G6, +3.2), varied FOV (about 2–3° lower normal error).
- Volume mostly did not: 20 views per object (V20) and 12-view data added to the mix (H3) gave nothing; doubling objects (E12) gave about 1 point.
- Varied FOV improves shape and the fixed-FOV mix improves ordering; no single run is best on both.
- Fine-tuning did not improve the depth head on freehand OpenSketch view A in any run scored on it.

## Reference

Released VGGT-1B with no fine-tuning.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| pretrained | Pretrained VGGT-1B, no fine-tuning | 72.6 | 36.8 | 3.47 | 79.4 / 74.2 |

## E series: training data

Which source of synthetic sketches to train on. All 50,000 updates. E3 is the baseline that most later runs modify. "Mask head" adds a foreground classification loss and a background depth penalty.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| E1 | CAD2Sketch release drawings only (1,990 designs) | 74.5 | 39.8 | 4.96 | 70.0 / 65.0 |
| E2 | E1 + mask head | 74.5 | 39.7 | 5.60 | 65.5 / 61.3 |
| E3 | **Baseline.** 10,000 G-Objaverse objects, 4 neighbouring views, procedural design sketches | 78.7 | 37.0 | 3.68 | 79.2 / 73.4 |
| E4 | E3 + mask head | 79.0 | 36.5 | 4.74 | 78.2 / 72.8 |
| E5 | Amazon Berkeley Objects (ABO), 6,088 objects, procedural design sketches | 79.0 | 32.8 | 3.73 | 77.8 / 74.6 |
| E6 | E5 + mask head | 80.2 | 33.4 | 4.59 | 76.8 / 74.5 |
| E7 | G-Objaverse + CAD2Sketch + ABO, mixed in proportion to object count | 81.6 | 33.0 | 3.65 | 75.1 / 71.8 |
| E8 | E7 + mask head | 80.6 | 34.0 | 4.63 | 73.6 / 71.0 |
| E9 | The same three sources with equal weight per source | 82.0 | 33.0 | 3.56 | 74.5 / 71.8 |
| E11 | E3's objects with 12 views spread around each object | 80.4 | 33.5 | 3.33 | – |
| E12 | 20,000 G-Objaverse objects, 4 neighbouring views | 79.8 | 34.0 | 3.62 | – |

## V series: views per object

E3's objects and recipe; only the pool of training views changes (one view is still sampled per update). 50,000 updates.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| V2 | 2 views on opposite sides | 79.4 | 34.2 | 3.32 | – |
| V5 | 5 spread views | 79.9 | 34.8 | 3.49 | – |
| V20 | 20 spread views | 78.8 | 35.4 | 3.65 | – |

## A series: extra losses and heads

E3 plus one loss or head, weights set by gradient balancing. 20,000 updates, so compare with E3 at 20,000 updates (about 81.1% ordering), not with E3's final row. Paired differences are in results section 4.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| A1 | Multi-scale local normal loss | 80.9 | 31.7 | 3.46 | 76.7 / 72.9 |
| A2 | Virtual-normal loss (planes through point triplets) | 79.5 | 35.6 | 3.75 | 76.9 / 72.4 |
| A3 | Pairwise depth-ranking loss | 81.0 | 33.1 | 3.38 | 77.1 / 72.1 |
| A4 | Camera head trained too | 81.4 | 32.8 | 3.47 | 77.5 / 73.1 |
| A5 | Point head trained too | 80.7 | 33.5 | 3.55 | 76.9 / 72.7 |

## F series: field of view

Meshes re-rendered by us, fixed FOV (39.6°) against FOV varied 15–55°. 20,000 updates. Compare F1 with F2 and F3 with F4.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| F1 | CAD meshes, fixed FOV | 78.2 | 38.7 | 4.56 | 76.3 / 71.4 |
| F2 | CAD meshes, varied FOV | 77.9 | 35.8 | 3.97 | 75.5 / 71.5 |
| F3 | G-Objaverse meshes, fixed FOV | 81.2 | 32.4 | 3.51 | – |
| F4 | G-Objaverse meshes, varied FOV | 80.9 | 30.2 | 3.19 | – |

## G series: augmentation

E3 plus one drawing augmentation. 50,000 updates.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| G1 | Re-draw the sketch every epoch | 79.4 | 35.0 | 3.59 | – |
| G2 | Stroke perturbation (width, opacity, blur, dropped strokes) | 79.9 | 35.0 | 3.48 | – |
| G3 | Camera homography applied to sketch and labels | 80.5 | 34.2 | 3.57 | – |
| G4 | Style mix: some sketches replaced by Informative Drawings contours | 79.8 | 34.5 | 3.42 | – |
| G5 | Hatching on the shaded side | 80.8 | 34.2 | 3.38 | – |
| G6 | All five together | 82.0 | 33.7 | 3.41 | – |

## H series: combined recipes

"Four augmentations" = re-draw, stroke perturbation, homography, hatching. 50,000 updates. H1 and H1s2 differ only in seed and give the yardstick for noise: 1.0 ordering point, 2.0° normals.

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| H1 | E9's three-source mix + four augmentations | 82.4 | 32.1 | 3.52 | – |
| H1s2 | H1 with a second seed | 81.4 | 34.1 | 3.78 | – |
| H2 | E11's 12-view data + four augmentations | 81.8 | 33.7 | 3.44 | – |
| H3 | Three-source mix using the 12-view G-Objaverse set + four augmentations | 82.4 | 31.8 | 3.66 | – |
| H5 | F4's varied-FOV G-Objaverse data + four augmentations | 80.9 | 29.7 | 3.05 | – |
| H6 | H1 + outline gaps and stray strokes | 82.1 | 32.2 | 3.51 | – |
| H7 | H1 + darker ink and fewer construction lines | 81.9 | 31.6 | 3.45 | – |
| H8 | Three sources all re-rendered with varied FOV + four augmentations + line loss | 81.8 | 29.6 | 2.89 | – |

## D series: line consistency

Using the sketch's own lines as a training signal. D1 is an analysis with no training (results section 11).

| ID | What it is | Ordering % | Normal error ° | AbsRel % | OpenSketch A / B % |
|---|---|---|---|---|---|
| D2 | H1 + label-free line-consistency loss | 83.2 | 31.9 | 3.55 | – |

## Running (no results yet)

| ID | What it is |
|---|---|
| D2s2 | D2 with a second seed, to test whether its ordering gain is more than seed luck |
| H9 | H8 without the line loss, to test whether the loss does anything under varied FOV |

## Other studies

These are not single fine-tuning arms on the table above; each has its own section in the results file.

| Study | What it tested | Results section |
|---|---|---|
| Learning rate, head only | Depth or point head alone on 500 objects at three learning rates | 1 |
| Recipe ablation | Confidence weighting and a learning-rate schedule, on two machines | 2 |
| Conventional backbones | VGG-16, ResNet-50 and DINOv2 encoders with a new depth decoder | 6 |
| Train vs test drawings | Ink darkness, off-object ink, outline coverage, drawing size and FOV in training data and in human sketches | 10 |
| D1 | Whether lines implied by predicted depth match the sketch, and whether that tracks depth error | 11 |
| Diffusion re-draw pilot | Whether Stable Diffusion + ControlNet can re-draw a sketch without moving its lines | 12 |

Earlier head-only, scaling and two-view runs (the `adroit`, `recipe-suite`, `informative-suite` collections) are in
`results/all-results.json` under their collection names and described in `docs/`.
