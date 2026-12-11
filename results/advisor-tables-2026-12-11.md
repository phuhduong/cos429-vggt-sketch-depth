# Results by experiment type (December 11, 2026)

Ordering = depth-order accuracy (%; chance 50). AbsRel after median scale alignment. Normals = mean angular error (deg, lower is better).
One training seed per row. Sections 1–2 and 3–5 use **different test sets**, so compare rows within a section, not across sections.

## 1. First ablation: learning rate, 500 objects, head-only (Informative Drawings input)

500 train / 20 validation / 210 test G-Objaverse objects; 5 epochs = 2,500 updates; only the named head trains; final checkpoint reported.
Synthetic columns: 210 test objects, view 00000. OpenSketch: 105 human drawings of 12 designs, 1 view, same head.

| Arm | Head | LR | Ordering | AbsRel % | Normals ° | OpenSketch |
|---|---|---|---|---|---|---|
| RGB photo, pretrained (reference ceiling) | depth | – | 92.1 | 3.18 | 14.5 | – |
| Canny edges, pretrained | depth | – | 74.6 | 5.27 | 27.6 | – |
| Canny edges, fine-tuned | depth | 1e-5 | 76.8 | 5.09 | 30.2 | 79.9 |
| Informative, pretrained | depth | – | 79.5 | 4.69 | 25.1 | 79.3 |
| Informative, fine-tuned | depth | 1e-5 | **81.6** | **4.46** | 28.0 | 79.3 |
| | depth | 5e-5 | 79.7 | 4.66 | 29.6 | 79.1 |
| | depth | 1e-4 | 80.6 | 4.58 | 31.1 | 79.4 |
| Informative, pretrained | point | – | 79.4 | 4.76 | 24.2 | 77.8 |
| Informative, fine-tuned | point | 1e-5 | 80.7 | 4.59 | 24.6 | 78.9 |
| | point | 5e-5 | 80.5 | 4.60 | 26.4 | 79.4 |
| | point | 1e-4 | 80.0 | 4.67 | 26.7 | 79.2 |

Takeaways: the lowest LR (1e-5) wins for both heads (chosen on validation, not test). Higher LR makes normals worse (depth head 28.0° → 31.1°). Fine-tuning improves ordering by ~1–2 points in-domain, but normals get worse than pretrained and OpenSketch does not move (79.1–79.4, within noise).

## 2. Recipe ablation at LR 1e-5 (same setup as section 1)

| Arm | Head | Ordering | AbsRel % | Normals ° | OpenSketch |
|---|---|---|---|---|---|
| control (fixed LR) | depth | 81.6 | 4.46 | 28.0 | 79.3 |
| LR schedule | depth | 81.2 | 4.47 | 27.4 | 79.3 |
| no confidence term | depth | **81.8** | **4.39** | **25.3** | 78.5 |
| both | depth | 81.6 | 4.43 | 25.7 | 78.7 |
| control (fixed LR) | point | 80.7 | 4.59 | 24.6 | 78.9 |
| LR schedule | point | 81.0 | 4.56 | 23.3 | 79.0 |
| no confidence term | point | 81.0 | 4.60 | 23.3 | 78.5 |
| both | point | **81.4** | 4.64 | **22.8** | 78.6 |

Takeaway: dropping the confidence term mostly removes the normal-error penalty (28.0° → 25.3°). No recipe change moves OpenSketch.

## 3. Training data (E series): aggregator + depth head trainable, LR 1e-6, 50k updates, ~10k objects

Evaluated on DifferSketching (real human sketches; selection split picks checkpoints, held-out split is reported) and OpenSketch views 1/2.
"Best" = best snapshot chosen on the selection split.

| ID | Training data | Ordering, sel (final) | Ordering, held-out (final) | Best ckpt, sel | AbsRel | Normals ° | OpenSketch v1 / v2 |
|---|---|---|---|---|---|---|---|
| – | pretrained VGGT | 72.8 | 72.6 | – | 0.031 | 34.0 | 79.4 / 74.2 |
| E1 | CAD2Sketch | 74.3 | – | – | – | – | – |
| E2 | CAD2Sketch + mask | 74.8 | – | – | 0.052 | ~37.5 | 65.5 / 61.3 |
| E3 | G-Objaverse design sketches | 77.5 | 78.7 | 81.3 (step 30k) | 0.034 | 35.5 | 79.2 / 73.5 |
| E4 | G-Objaverse design sketches + mask | 78.3 | 79.0 | 81.3 (step 20k) | 0.043 | 34.5 | 78.2 / 72.8 |
| E5 | ABO | 79.2 | 79.0 | 81.0 (step 24k) | 0.034 | 31.2 | 77.8 / **74.6** |
| E6 | ABO + mask | running | | | | | |
| E7 | all sources mixed | running | | | | | |
| E8 | all sources mixed + mask | running | | 81.3 (step 10k, so far) | | | |
| E9 | all sources, equal weight per source | running | | 80.8 (step 10k, so far) | | 29.7 | |
| E11 | E3 with 12 views per object (vs 4) | data being prepared | | | | | |

Takeaways: G-Objaverse design sketches and ABO both give about +6 held-out ordering on human sketches while keeping OpenSketch near pretrained;
CAD2Sketch hurts OpenSketch badly (and its style was built from OpenSketch strokes, so it is also contaminated).
Every run peaks at 10k–30k updates and declines after (E3: 81.3 → 77.5), which motivates E11.

## 4. Losses and extra heads (A series): E3's recipe + one change, 20k updates

Compared with E3 at the same step (20k). Point-head normals are reported because A1/A2 target normals.

| ID | Change | Ordering, sel | Ordering, held-out | Normals ° (depth) | Normals ° (point) | AbsRel | OpenSketch v1 / v2 |
|---|---|---|---|---|---|---|---|
| E3 @ 20k | baseline | 80.8 | pending | 31.2 | 29.7 | 0.031 | pending |
| A1 | multi-scale depth-normal loss | 81.0 | 80.9 | **30.0** | 29.5 | 0.031 | 76.8 / 72.9 |
| A2 | virtual-normal loss | 79.1 | 79.5 | 33.3 | 30.4 | 0.033 | 76.9 / 72.4 |
| A3 | ranking loss | 80.8 | 81.0 | 31.4 | 29.6 | **0.030** | 77.1 / 72.1 |
| A4 | camera head | **81.1** | **81.4** | 30.9 | 29.5 | 0.031 | **77.5 / 73.1** |
| A5 | point head (joint) | 80.7 | 80.7 | 31.5 | 29.8 | 0.031 | 76.9 / 72.7 |

Takeaways: losses move ordering by tenths of a point (likely noise); A1 gives the one clear gain (normals −1.1°); A2 hurts.
E3's OpenSketch and held-out scores at 20k are being computed now; until then the A arms' ~2-point OpenSketch gap to E3's final cannot be attributed to the losses.

## 5. Field of view (F series)

| ID | Data | Ordering, sel | Ordering, held-out | Normals ° | AbsRel | OpenSketch v1 / v2 |
|---|---|---|---|---|---|---|
| F1 | CAD2Sketch re-rendered, fixed 39.6° FOV | 77.3 | 78.2 | 37.5 | 0.042 | 76.3 / 71.4 |
| F2 | CAD2Sketch re-rendered, FOV 15–55° | 77.4 | 77.9 | 33.8 | 0.035 | 75.5 / 71.5 |
| F3 | G-Objaverse re-rendered, fixed FOV | evaluating | | | | |
| F4 | G-Objaverse re-rendered, FOV 15–55° | evaluating | | | | |

Takeaway so far: varying the field of view helps normals and AbsRel but not ordering or OpenSketch. Re-rendering CAD2Sketch
already removes most of its OpenSketch damage (E2 65.5 → F1 76.3).

## 6. Conventional backbones (teammate's branch, for context)

500 objects, Informative Drawings (contour style), 630 updates, small conv decoder; synthetic test = 210 objects (as in sections 1–2).

| Model | Ordering | AbsRel % | Normals ° | OpenSketch |
|---|---|---|---|---|
| VGG-16, random init | 58.8 | 6.52 | 38.1 | 53.3 |
| VGG-16, ImageNet | 63.7 | 6.40 | 38.5 | 61.7 |
| ResNet-50, ImageNet | 64.6 | 6.71 | 38.7 | 53.2 |
| DINOv2 ViT-S/14, frozen + decoder | 70.0 | 5.80 | 38.0 | 70.9 |
| VGGT pretrained, Informative input (section 1) | 79.5 | 4.69 | 25.1 | 79.3 |

Not a controlled comparison (different drawing style and training budget), but the gap is large: ~10 points of ordering and 13° of normal error separate the best backbone from untouched VGGT.
