# Results by experiment type (December 11, 2026)

Ordering = depth-order accuracy (%; chance 50). AbsRel after median scale alignment. Normals = mean angular error (deg, lower is better).
One training seed per row. Sections 1–2 and 3–5 use **different test sets**, so compare rows within a section, not across sections.

## Key findings to keep

**Views spread around the object beat the same number of views bunched on one side (V2 vs E3, December 12).**
Same 10,000 G-Objaverse objects, same recipe and 50k updates; only the training views differ:

| Arm | Views per object | Which views | Held-out ordering | Normals ° (sel) | AbsRel (sel) |
|---|---|---|---|---|---|
| E3 | 4 | 0, 1, 2, 3: neighbouring cameras, one side of the object | 78.7 | 35.5 | |
| V2 | 2 | 0 and 12: opposite sides of the object | 79.4 | 32.4 | 0.030 |

V2 minus E3 on the 83 held-out DifferSketching models (paired bootstrap, 95% CI): ordering +0.73 [−0.26, +1.72] (not
significant), normals −2.75° [−3.46, −2.03] and AbsRel −0.0036 [−0.0048, −0.0024] (both significant). Half as many
drawings, from cameras spread around the object, give equal depth ordering and clearly better surface shape. So when
choosing training views, cover the object from different sides before adding more views; and comparisons with E3
(and E12, and the G-Objaverse part of E9, which use the same bunched views 0–3) mix view count with view spread. Details: section 8.

**Most of the novice-vs-professional gap is missing and stray lines, not drawing style (G6 on DifferSketching, December 12).**
Every arm scores about 3.5 ordering points lower on novice sketches than on professional ones, and no improvement so far
has closed that gap (E3 −3.7, E9 −3.6, G6 −3.3; held-out). We evaluate on DifferSketching's stroke-registered sketches,
where each stroke is already snapped onto the 3D model, so proportion and placement errors are largely removed. Coverage
of true geometry, measured per sketch against each view's ground-truth mask and normals (G6, all 125 models):

| Cue | Novice | Professional |
|---|---|---|
| Outline covered (ink within 3 px of the true silhouette) | 84.8% | 92.7% |
| Interior creases covered (normal change > 30°) | 81.1% | 85.8% |
| Ink outside the object | 5.7% | 2.5% |
| Total ink (% of pixels) | 3.4 | 3.5 |

Novices use as much ink, but leave gaps in the outline and put more lines off the object. (Correction, December 13:
the claim below that training drawings have no off-object lines is wrong for the design sketches; see section 10.) In a linear model of per-sketch
ordering, controlling for ink amount alone leaves the professional advantage almost unchanged (+3.1 → +3.0 points);
controlling for coverage shrinks it to +1.2 points. Outline coverage (+1.6 points per +10%) and ink outside the object
(−2.1 points per +10%) matter most. Correlational, one arm, sketches of the same model are not independent.
Implication: our training drawings (procedural design sketches, CAD2Sketch, Informative Drawings) have near-complete
outlines and no off-object lines. Only G2's random stroke dropout (5–25% of strokes, anywhere) breaks outlines, and
nothing adds stray lines, so an augmentation that targets outline gaps and adds off-object strokes addresses most of the gap.
Script: scripts/analysis/differsketching_cues.py <dir with ARM/samples>.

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

| ID  | Training data                        | Ordering, sel (final) | Ordering, held-out (final) | Best ckpt, sel          | AbsRel | Normals ° | OpenSketch v1 / v2 |
| --- | ------------------------------------ | --------------------- | -------------------------- | ----------------------- | ------ | --------- | ------------------ |
| –   | pretrained VGGT                      | 72.8                  | 72.6                       | –                       | 0.031  | 34.0      | 79.4 / 74.2        |
| E1  | CAD2Sketch                           | 74.3                  | –                          | –                       | –      | –         | –                  |
| E2  | CAD2Sketch + mask                    | 74.8                  | –                          | –                       | 0.052  | ~37.5     | 65.5 / 61.3        |
| E3  | G-Objaverse design sketches          | 77.5                  | 78.7                       | 81.3 (step 30k)         | 0.034  | 35.5      | 79.2 / 73.5        |
| E4  | G-Objaverse design sketches + mask   | 78.3                  | 79.0                       | 81.3 (step 20k)         | 0.043  | 34.5      | 78.2 / 72.8        |
| E5  | ABO                                  | 79.2                  | 79.0                       | 81.0 (step 24k)         | 0.034  | 31.2      | 77.8 / **74.6**    |
| E6  | ABO + mask                           | 80.7                  | 80.2                       |                         | 0.043  | 31.9      | 76.8 / 74.5        |
| E7  | all sources mixed                    | 81.1                  | 81.6                       |                         | 0.033  | 31.5      | 75.1 / 71.8        |
| E8  | all sources mixed + mask             | 80.2                  | 80.6                       | 81.3 (step 10k)         | 0.042  | 32.0      | 73.6 / 71.0        |
| E9  | all sources, equal weight per source | **81.8**              | **82.0**                   | 80.8 (step 10k)         | 0.032  | 31.4      | 74.5 / 71.8        |
| E11 | E3 with 12 views per object (vs 4)   | data being prepared   |                            |                         |        |           |                    |

Takeaways: mixing every source with equal weight per source (E9) is the best final model on human sketches (held-out 82.0, +9.4 over
pretrained); the plain mix (E7) is next (81.6). Mixing costs OpenSketch (E9 74.5 / 71.8 vs E3 79.2 / 73.5). The mask head
is inconsistent: it hurts the mix (E8 < E7 by 1.0 held-out), helps ABO (E6 > E5 by 1.2) and is neutral on G-Objaverse (E4 ≈ E3).
Paired bootstrap vs E3 final (both 50k updates; same method as section 4):

| Arm | Split | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |
|---|---|---|---|---|
| E7 | selection (42 models) | +3.59 [+2.11, +5.12]* | -3.92 [-5.08, -2.80]* | -0.0009 [-0.0026, +0.0008] |
| E7 | held-out (83 models) | +2.79 [+1.91, +3.73]* | -3.93 [-4.78, -3.06]* | -0.0003 [-0.0016, +0.0011] |
| E9 | selection (42 models) | +4.33 [+2.80, +5.88]* | -4.05 [-5.22, -2.94]* | -0.0016 [-0.0033, -0.0001]* |
| E9 | held-out (83 models) | +3.25 [+2.34, +4.15]* | -3.94 [-4.79, -3.17]* | -0.0012 [-0.0026, +0.0001] |

Mixing sources is a real, significant gain over G-Objaverse alone at 50k: about +3 ordering and −4° normals on held-out models.
G-Objaverse design sketches and ABO both give about +6 held-out ordering on human sketches while keeping OpenSketch near pretrained;
CAD2Sketch hurts OpenSketch badly (and its style was built from OpenSketch strokes, so it is also contaminated).
Every run peaks at 10k–30k updates and declines after (E3: 81.3 → 77.5), which motivates E11.

## 4. Losses and extra heads (A series): E3's recipe + one change, 20k updates

Compared with E3 at the same step (20k). Point-head normals are reported because A1/A2 target normals.

| ID       | Change                        | Ordering, sel | Ordering, held-out | Normals ° (depth) | Normals ° (point) | AbsRel    | OpenSketch v1 / v2 |
| -------- | ----------------------------- | ------------- | ------------------ | ----------------- | ----------------- | --------- | ------------------ |
| E3 @ 20k | baseline                      | 80.8          | 81.1               | 31.2              | 29.7              | 0.031     | 77.5 / 73.0        |
| A1       | multi-scale depth-normal loss | 81.0          | 80.9               | **30.0**          | 29.5              | 0.031     | 76.8 / 72.9        |
| A2       | virtual-normal loss           | 79.1          | 79.5               | 33.3              | 30.4              | 0.033     | 76.9 / 72.4        |
| A3       | ranking loss                  | 80.8          | 81.0               | 31.4              | 29.6              | **0.030** | 77.1 / 72.1        |
| A4       | camera head                   | **81.1**      | **81.4**           | 30.9              | 29.5              | 0.031     | **77.5 / 73.1**    |
| A5       | point head (joint)            | 80.7          | 80.7               | 31.5              | 29.8              | 0.031     | 76.9 / 72.7        |

Paired bootstrap against E3 @ 20k on DifferSketching (depth head): per-sketch scores averaged per 3D model, 2,000 resamples of
models, the same models for both runs. Δ = arm − E3; * = 95% interval excludes zero. Lower is better for normals and AbsRel.

| Arm | Split (models)  | Ordering Δ [95% CI]    | Normals Δ° [95% CI]     | AbsRel Δ [95% CI]            |
| --- | --------------- | ---------------------- | ----------------------- | ---------------------------- |
| A1  | selection (42)  | +0.19 [−0.42, +0.91]   | −1.12 [−1.39, −0.85] *  | −0.0003 [−0.0008, +0.0002]   |
| A1  | held-out (83)   | −0.19 [−0.68, +0.33]   | −1.21 [−1.56, −0.91] *  | −0.0007 [−0.0013, −0.0002] * |
| A2  | selection (42)  | −1.69 [−2.31, −1.05] * | +2.18 [+1.76, +2.61] *  | +0.0021 [+0.0015, +0.0027] * |
| A2  | held-out (83)   | −1.60 [−2.17, −1.06] * | +2.67 [+2.24, +3.11] *  | +0.0022 [+0.0016, +0.0028] * |
| A3  | selection (42)  | −0.03 [−0.56, +0.53]   | +0.27 [−0.10, +0.66]    | −0.0010 [−0.0015, −0.0004] * |
| A3  | held-out (83)   | −0.06 [−0.56, +0.43]   | +0.23 [−0.03, +0.47]    | −0.0015 [−0.0021, −0.0010] * |
| A4  | selection (42)  | +0.32 [−0.17, +0.84]   | −0.24 [−0.58, +0.16]    | −0.0003 [−0.0008, +0.0001]   |
| A4  | held-out (83)   | +0.37 [−0.14, +0.85]   | −0.14 [−0.36, +0.09]    | −0.0006 [−0.0012, −0.0001] * |
| A5  | selection (42)  | −0.15 [−0.91, +0.64]   | +0.31 [−0.02, +0.71]    | +0.0003 [−0.0004, +0.0010]   |
| A5  | held-out (83)   | −0.43 [−0.99, +0.16]   | +0.58 [+0.31, +0.84] *  | +0.0002 [−0.0006, +0.0010]   |

Takeaways:
- **No loss changes depth ordering significantly** (all intervals include zero except A2's, which is negative).
- **A1 (multi-scale depth-normal) is a real gain:** normals improve by ~1.2° on both splits, and AbsRel slightly, with no cost to ordering.
- **A3 (ranking) slightly improves AbsRel** (−0.0015 on held-out, ~4% relative) without changing ordering, despite being designed for ordering.
- **A4 (camera head)** gives the largest ordering gain (+0.37) but its interval includes zero; only its small AbsRel gain on held-out is significant.
- **A2 (virtual normal) hurts every metric; A5 (point head) makes held-out normals slightly worse.**
- **OpenSketch:** E3 @ 20k scores 77.5 / 73.0, the same range as the A arms (76.8–77.5 / 72.1–73.1). So their gap to E3's final checkpoint (79.2 / 73.5) is due to training length, not the losses. Note that OpenSketch *rises* from 20k to 50k updates while DifferSketching ordering falls (81.1 → 78.7 held-out): the two benchmarks prefer different stopping points.

## 5. Field of view (F series)

| ID | Data | Ordering, sel | Ordering, held-out | Normals ° | AbsRel | OpenSketch v1 / v2 |
|---|---|---|---|---|---|---|
| F1 | CAD2Sketch re-rendered, fixed 39.6° FOV | 77.3 | 78.2 | 37.5 | 0.042 | 76.3 / 71.4 |
| F2 | CAD2Sketch re-rendered, FOV 15–55° | 77.4 | 77.9 | 33.8 | 0.035 | 75.5 / 71.5 |
| F3 | G-Objaverse re-rendered, fixed 39.6° FOV | **81.4** | **81.2** | 30.4 | 0.031 | 78.2 / **75.7** |
| F4 | G-Objaverse re-rendered, FOV 15–55° | 80.1 | 80.9 | **28.3** | **0.029** | 78.0 / 74.8 |

All F arms train for 20k updates, so compare them with E3 at 20k (sel 80.8, held-out 81.1, normals 31.2°, OpenSketch 77.5 / 73.0).
Takeaway: varying the field of view helps normals and AbsRel in both pairs (F2 vs F1: −3.7°; F4 vs F3: −2.1°) but not ordering.
Re-rendering G-Objaverse at a fixed FOV (F3) is level with E3@20k on ordering and better on OpenSketch view 2 (75.7 vs 73.0).
Re-rendering CAD2Sketch already removes most of its OpenSketch damage (E2 65.5 → F1 76.3).

Paired bootstrap vs E3@20k (DifferSketching models resampled, 2,000 draws, depth head; * = 95% CI excludes 0; normals and AbsRel: lower is better):

| Arm | Split | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |
|---|---|---|---|---|
| F3 | selection (42 models) | +0.62 [-0.49, +1.73] | -0.75 [-1.40, -0.19]* | -0.0000 [-0.0012, +0.0012] |
| F3 | held-out (83 models) | +0.11 [-0.66, +0.92] | -0.50 [-0.92, -0.12]* | -0.0003 [-0.0013, +0.0008] |
| F4 | selection (42 models) | -0.81 [-2.40, +0.56] | -2.85 [-3.64, -2.13]* | -0.0022 [-0.0039, -0.0004]* |
| F4 | held-out (83 models) | -0.16 [-1.19, +0.82] | -2.66 [-3.21, -2.13]* | -0.0034 [-0.0048, -0.0020]* |

Neither F arm changes ordering. Varying the field of view (F4) gives the largest significant shape gain of any arm so far
(normals −2.7°, AbsRel −0.003 on held-out), larger than A1's multi-scale normal loss (−1.2°).

## 7. Data augmentation (G series): E3's recipe (50k updates) + one augmentation, DifferSketching only

Augmentations are applied on the fly in training (sketch_depth/augment.py); evaluation inputs are unchanged.
Baseline is E3 final (sel 77.5, held-out 78.7, normals 35.5°). Samples of every augmentation: scripts/augment_viewer.py.

| ID | Augmentation | Ordering, sel | Ordering, held-out | Normals ° (sel) | AbsRel |
|---|---|---|---|---|---|
| G1 | design sketch re-drawn every epoch | 78.7 | 79.4 | 33.0 | 0.032 |
| G2 | stroke perturbation (thickness, dropout, pressure, blur) | **79.1** | 79.9 | 32.9 | **0.030** |
| G3 | camera-rotation homography (±10° yaw/pitch/roll, zoom 0.85–1.15, shift; depth recomputed) | 78.3 | **80.5** | 32.4 | 0.032 |
| G4 | style mix (30% Informative Drawings) | 78.6 | 79.8 | 32.9 | 0.031 |
| G5 | hatching from true normals | **80.1** | 80.8 | **32.1** | **0.030** |
| G6 | all of the above | 78.8 | **82.0** | **32.7** | 0.031 |

Paired bootstrap vs E3 final (* = 95% CI excludes 0):

| Arm | Split | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |
|---|---|---|---|---|
| G1 | selection (42 models) | +1.24 [-0.23, +2.73] | -2.48 [-3.55, -1.62]* | -0.0017 [-0.0027, -0.0007]* |
| G1 | held-out (83 models) | +0.69 [+0.12, +1.31]* | -1.94 [-2.44, -1.44]* | -0.0009 [-0.0017, -0.0001]* |
| G3 | selection (42 models) | +0.80 [-1.15, +2.31] | -3.07 [-4.04, -2.12]* | -0.0023 [-0.0035, -0.0012]* |
| G3 | held-out (83 models) | +1.70 [+0.79, +2.63]* | -2.78 [-3.50, -2.06]* | -0.0011 [-0.0020, -0.0001]* |
| G5 | selection (42 models) | +2.59 [+1.34, +3.98]* | -3.34 [-4.32, -2.46]* | -0.0039 [-0.0050, -0.0030]* |
| G5 | held-out (83 models) | +2.06 [+1.23, +2.92]* | -2.78 [-3.50, -2.12]* | -0.0030 [-0.0039, -0.0021]* |
| G4 | selection (42 models) | +1.18 [-0.12, +2.49] | -2.58 [-3.56, -1.70]* | -0.0030 [-0.0042, -0.0019]* |
| G4 | held-out (83 models) | +1.15 [+0.41, +1.90]* | -2.47 [-3.08, -1.86]* | -0.0026 [-0.0038, -0.0015]* |
| G2 | selection (42 models) | +1.70 [+1.01, +2.50]* | -2.51 [-3.32, -1.83]* | -0.0037 [-0.0045, -0.0029]* |
| G2 | held-out (83 models) | +1.28 [+0.58, +1.90]* | -1.96 [-2.50, -1.37]* | -0.0020 [-0.0028, -0.0012]* |
| G6 | selection (42 models) | +1.40 [-0.68, +2.86] | -2.72 [-3.68, -1.72]* | -0.0027 [-0.0040, -0.0015]* |
| G6 | held-out (83 models) | +3.30 [+2.40, +4.29]* | -3.30 [-4.09, -2.55]* | -0.0027 [-0.0037, -0.0016]* |

Every augmentation finished so far helps significantly on held-out models. Combining them (G6) gives the largest gain:
+3.3 ordering and −3.3° normals over E3, the same held-out ordering as the best data mix (E9, 82.0) from G-Objaverse alone.
Singly, hatching is strongest (+2.1 / −2.8°, significant on both splits), then the homography +1.7 / −2.8°, strokes +1.3 / −2.0° (and the best AbsRel), style mix +1.2 / −2.5°, re-drawing +0.7 / −1.9°. Both still sit below the late-training peak of E3 (81.3 at 30k), so they reduce, but do not remove, the
decline after ~20k updates.

## 8. More data per object and more objects (V series, E11, E12): E3's recipe, 50k updates, DifferSketching only

E3 uses 4 design-sketch views per object over 10k G-Objaverse objects. The V arms change the views per object (same objects);
E12 doubles the objects (20k, 4 views). Same 50k updates everywhere, so more data means fewer repeats, not more training.

**Caveat: E3's 4 views are bunched, the V arms' views are spread.** E3 (and E12) use G-Objaverse views 0–3, neighbouring
cameras on one arc of the orbit. The V arms and E11 spread their views around the orbit (V2: 0, 12; V5: 0, 4, 10, 14, 20;
E11: every even view 0–22; V20: 20 of the 24). So E3 vs a V arm mixes view count with view spread; the view-count curve
should be read within V2 → V5 → E11 → V20. V2 matching E3 with half the views shows that spread matters at least as much
as count.

| ID | Views × objects | Ordering, sel | Ordering, held-out | Normals ° (sel) | AbsRel |
|---|---|---|---|---|---|
| V2 | 2 × 10k (spread) | 78.4 | 79.4 | 32.4 | 0.030 |
| E3 | 4 × 10k (bunched) | 77.5 | 78.7 | 35.5 | |
| V5 | 5 × 10k (spread) | 78.9 | 79.9 | 32.9 | 0.031 |
| E11 | 12 × 10k (spread) | **80.4** | **80.4** | **31.9** | **0.029** |
| V20 | 20 × 10k (spread) | 79.0 | 78.8 | 33.6 | 0.032 |
| E12 | 4 × 20k (bunched) | 80.2 | 79.8 | 32.2 | 0.032 |

Paired bootstrap vs E3 final (* = 95% CI excludes 0):

| Arm | Split | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |
|---|---|---|---|---|
| V2 | selection (42 models) | +0.92 [-0.47, +2.38] | -3.09 [-3.99, -2.18]* | -0.0044 [-0.0056, -0.0031]* |
| V2 | held-out (83 models) | +0.73 [-0.26, +1.72] | -2.75 [-3.46, -2.03]* | -0.0036 [-0.0048, -0.0024]* |
| V5 | selection (42 models) | +1.47 [+0.20, +2.69]* | -2.57 [-3.54, -1.71]* | -0.0033 [-0.0042, -0.0023]* |
| V5 | held-out (83 models) | +1.22 [+0.58, +1.89]* | -2.18 [-2.77, -1.62]* | -0.0019 [-0.0027, -0.0010]* |
| E11 | selection (42 models) | +2.95 [+1.57, +4.44]* | -3.54 [-4.67, -2.57]* | -0.0047 [-0.0059, -0.0035]* |
| E11 | held-out (83 models) | +1.75 [+0.84, +2.64]* | -3.44 [-4.19, -2.75]* | -0.0035 [-0.0047, -0.0023]* |
| E12 | selection (42 models) | +2.70 [+1.42, +4.14]* | -3.27 [-4.20, -2.34]* | -0.0023 [-0.0035, -0.0013]* |
| E12 | held-out (83 models) | +1.15 [+0.22, +2.09]* | -3.01 [-3.76, -2.28]* | -0.0007 [-0.0020, +0.0010] |

Both kinds of extra data help significantly. Per new drawing, more views of the same objects (E11: 3× the drawings) beat
more objects (E12: 2× the drawings) on held-out ordering and AbsRel, though the two CIs overlap. Within the spread-view
series, the curve is shallow and not monotone. Paired bootstrap vs V2 (2 spread views), held-out:

| Arm | Ordering Δ [95% CI] | Normals Δ° [95% CI] | AbsRel Δ [95% CI] |
|---|---|---|---|
| V5 (5 views) | +0.49 [-0.29, +1.36] | +0.57 [+0.05, +1.04]* | +0.0017 [+0.0007, +0.0027]* |
| E11 (12 views) | +1.03 [-0.01, +2.10] | -0.70 [-1.24, -0.14]* | +0.0001 [-0.0011, +0.0013] |

Going from 2 to 12 spread views adds about +1 ordering (borderline) and −0.7° normals; 5 views is slightly worse than 2 on
normals and AbsRel. With one seed per arm, differences under ~1 point are within run-to-run noise. Most of the benefit of
more data per object comes from spreading the views; adding views beyond two gives a small further gain. V20 completes the
curve: 20 views end below 12 (held-out ordering 78.8 vs 80.4, normals 35.4° vs E11), so views beyond 12 do not help.
V20 scored 81.1 on selection at step 10k and 76.7 at step 40k, the same late decline as E3.

## 9. Combined recipes (H series) and seed noise (December 13)

All 50k updates, aggregator + depth head, LR 1e-6, final checkpoint, DifferSketching depth head. "Four augmentations" =
re-draw, stroke perturbation (p 0.7), camera homography (p 0.7), hatching (p 0.4); the style mix is not used.

| ID | Recipe | Ordering, sel | Ordering, held-out | Normals ° sel / held-out | AbsRel sel / held-out |
|---|---|---|---|---|---|
| H1 | E9's three-source mix + four augmentations | 80.7 | **82.4** | 30.4 / 32.1 | 0.032 / 0.035 |
| H1s2 | H1, second seed (20261208) | 80.0 | 81.4 | 32.5 / 34.1 | 0.033 / 0.038 |
| H2 | 12 spread views (E11's data) + four augmentations | 80.7 | 81.8 | 32.3 / 33.7 | 0.031 / 0.034 |
| H3 | three-source mix with the 12-view G-Objaverse set + four augmentations | 80.9 | **82.4** | 30.8 / 31.8 | 0.034 / 0.037 |
| H5 | G-Objaverse re-rendered with FOV 15–55° (F4's data) + four augmentations | 80.9 | 80.9 | **27.7 / 29.7** | **0.026 / 0.031** |

- **Seed noise: about 1 ordering point and 2° of normals.** H1 and H1s2 differ only in the seed and end 1.0 ordering
  point, 2.0° and 0.003 AbsRel apart on held-out. H1, H3, E9 (82.0), G6 (82.0) and H2 cannot be ranked on ordering from
  one seed each. Paired bootstraps for H1s2, H6 and D2 are in 9b.
- **Adding the 12-view data to the mix (H3 vs H1) shows no gain** beyond that noise.
- **H5 has the best shape of any 50k run:** held-out normals 2.4° better than the better H1 seed and the lowest final
  AbsRel, with ordering inside seed noise of the others. Varied FOV and augmentation stack (F4 at 20k: 28.3° / 0.029 sel).
  Only G-Objaverse has varied-FOV renders so far; ABO is being re-rendered so the three-source mix can use it.
- Variety, not volume, is what has helped: sources (E3 → E9 +3.3), augmentations (E3 → G6 +3.3), FOV, view spread.
  More of the same has not: 12 → 20 views (V20), 12-view data added to the mix (H3), and 2× objects (E12) only +1.15.

### 9b. H6 and D2: additions to H1 (December 14)

Same recipe as H1 plus one change; final checkpoint, depth head.

| ID | Change to H1 | Ordering, sel | Ordering, held-out | Normals ° sel / held-out | AbsRel sel / held-out |
|---|---|---|---|---|---|
| H6 | outline gaps and stray strokes (p 0.6) | 80.9 | 82.1 | 30.7 / 32.2 | 0.032 / 0.035 |
| D2 | label-free line-consistency loss (weight 1.3) | **82.0** | **83.2** | 30.2 / 31.9 | 0.032 / 0.036 |

Paired bootstrap over 3D models (2,000 resamples, all models with a score; `scripts/bootstrap_vs_baseline.py`), arm minus
baseline, 95% interval, * = excludes zero:

| Arm | Baseline | Split | Ordering Δ | Normals Δ° | AbsRel Δ |
|---|---|---|---|---|---|
| D2 | H1 | selection | +1.29 [+0.43, +2.27]* | −0.26 [−0.59, +0.10] | −0.0000 [−0.0008, +0.0008] |
| D2 | H1 | held-out | +0.78 [−0.01, +1.54] | −0.14 [−0.52, +0.22] | +0.0003 [−0.0004, +0.0011] |
| D2 | H1s2 | selection | +2.05 [+0.87, +3.47]* | −2.36 [−3.01, −1.70]* | −0.0014 [−0.0027, −0.0002]* |
| D2 | H1s2 | held-out | +1.80 [+1.07, +2.55]* | −2.15 [−2.73, −1.55]* | −0.0023 [−0.0035, −0.0013]* |
| H6 | H1 | selection | +0.25 [−0.66, +1.25] | +0.23 [−0.25, +0.69] | +0.0001 [−0.0009, +0.0012] |
| H6 | H1 | held-out | −0.30 [−0.99, +0.41] | +0.10 [−0.31, +0.55] | −0.0000 [−0.0009, +0.0009] |
| H6 | H1s2 | selection | +1.01 [−0.32, +2.48] | −1.87 [−2.56, −1.17]* | −0.0013 [−0.0025, −0.0001]* |
| H6 | H1s2 | held-out | +0.73 [−0.14, +1.69] | −1.91 [−2.54, −1.25]* | −0.0026 [−0.0038, −0.0014]* |
| H1s2 | H1 | selection | −0.76 [−1.92, +0.35] | +2.10 [+1.38, +2.79]* | +0.0014 [+0.0001, +0.0028]* |
| H1s2 | H1 | held-out | −1.02 [−1.98, −0.08]* | +2.01 [+1.53, +2.50]* | +0.0026 [+0.0014, +0.0039]* |

- **D2 has the highest ordering of any run on both splits** (previous best held-out: H1 and H3 at 82.4; selection: E9 at
  81.8). It is ahead of both H1 seeds, clearly in three of four comparisons; the held-out gap over the better seed just
  touches zero. Normals and AbsRel are unchanged from H1. One D2 seed only.
- **The two H1 seeds differ from each other by more than their bootstrap intervals** (last two rows). The intervals
  resample test models with the weights fixed, so they understate run-to-run variation. D2's gain over H1 (+0.8 to +1.3)
  is the same size as the seed gap; a second D2 seed is needed before calling it an effect of the loss.
- **H6 is indistinguishable from H1** and better only than the weaker seed. Consistent with section 10: training drawings
  already have more off-object ink than DifferSketching, and stray strokes add to it.
- D1 (section 11) predicted little from this loss: line/ink overlap did not track depth error per sketch. D2 improving
  ordering anyway means overlap as a per-sketch diagnostic and overlap as a training signal behave differently.

### 9c. H7: darker ink and fewer construction lines (December 14)

H1 plus darker ink (p 0.7) and construction lines kept in only half the re-drawn sketches; final checkpoint, depth head.

| ID | Ordering, sel | Ordering, held-out | Normals ° sel / held-out | AbsRel sel / held-out |
|---|---|---|---|---|
| H7 | 80.0 | 81.9 | 30.8 / 31.6 | 0.032 / 0.035 |

| Arm | Baseline | Split | Ordering Δ | Normals Δ° | AbsRel Δ |
|---|---|---|---|---|---|
| H7 | H1 | selection | −0.63 [−1.70, +0.59] | +0.35 [−0.42, +1.36] | +0.0001 [−0.0011, +0.0012] |
| H7 | H1 | held-out | −0.55 [−1.37, +0.27] | −0.49 [−1.04, +0.05] | −0.0007 [−0.0015, +0.0003] |
| H7 | H1s2 | selection | +0.14 [−1.36, +1.89] | −1.74 [−2.62, −0.79]* | −0.0014 [−0.0029, +0.0002] |
| H7 | H1s2 | held-out | +0.47 [−0.45, +1.42] | −2.50 [−2.98, −2.03]* | −0.0032 [−0.0047, −0.0018]* |

- **H7 is indistinguishable from H1** on all three measures and sits between the two H1 seeds on ordering. Matching
  DifferSketching's pen darkness and thinning the construction lines did not improve transfer.
- With H6, both appearance fixes suggested by section 10 are now tested and neither helps. The measured gaps in ink
  darkness, off-object ink and outline coverage are real but do not appear to be what limits accuracy. Field of view
  (H5) and drawing size are the section 10 gaps not yet tested inside the three-source mix.

### 9d. H8: combined run (December 14)

Equal mix of three sources, each re-rendered at FOV 15–55° with procedural sketches (G-Objaverse 9,737 training objects,
ABO 5,883, CAD meshes 1,701), + the four augmentations + D2's line loss (weight 1.3). 50k updates, final checkpoint,
depth head. Differs from H1 in three ways at once: FOV on every source, procedural CAD drawings instead of the
CAD2Sketch release, and the line loss.

| ID | Ordering, sel | Ordering, held-out | Normals ° sel / held-out | AbsRel sel / held-out |
|---|---|---|---|---|
| H8 | 80.6 | 81.8 | 28.1 / **29.6** | 0.026 / **0.029** |

| Baseline | Split | Ordering Δ | Normals Δ° | AbsRel Δ |
|---|---|---|---|---|
| H1 | selection | −0.02 [−1.02, +0.98] | −2.34 [−3.12, −1.54]* | −0.0057 [−0.0073, −0.0044]* |
| H1 | held-out | −0.60 [−1.59, +0.30] | −2.50 [−3.02, −2.02]* | −0.0063 [−0.0075, −0.0050]* |
| H1s2 | selection | +0.74 [−0.50, +2.04] | −4.44 [−5.32, −3.59]* | −0.0072 [−0.0084, −0.0059]* |
| H1s2 | held-out | +0.43 [−0.55, +1.43] | −4.51 [−5.03, −3.99]* | −0.0089 [−0.0104, −0.0075]* |
| H5 | selection | −0.11 [−1.68, +1.21] | +0.41 [−0.56, +1.63] | −0.0001 [−0.0017, +0.0016] |
| H5 | held-out | +0.99 [−0.03, +1.95] | −0.13 [−0.71, +0.43] | −0.0016 [−0.0026, −0.0006]* |
| D2 | selection | −1.31 [−2.39, −0.22]* | −2.08 [−2.85, −1.25]* | −0.0057 [−0.0073, −0.0043]* |
| D2 | held-out | −1.38 [−2.27, −0.49]* | −2.36 [−2.97, −1.77]* | −0.0066 [−0.0081, −0.0051]* |

- **Best surface shape of any run, with ordering at H1's level.** Held-out AbsRel 0.029 is the lowest so far (H5 0.031)
  and normals match H5. Against both H1 seeds, normals improve by 2.5–4.5° and AbsRel by 0.006–0.009, beyond the 2.0° /
  0.003 seed gap; ordering is inside seed noise.
- **Versus H5 (varied FOV, G-Objaverse only):** adding the other two sources and the line loss gives about +1 held-out
  ordering point (interval touches zero) and slightly lower AbsRel; normals unchanged. On selection the two are tied.
- **D2's ordering gain did not carry over.** H8 has the same line loss yet is 1.3–1.4 ordering points below D2 on both
  splits. Either varied FOV costs ordering (F2 vs F1 and F4 vs F3 showed small negative, non-significant changes), or
  D2's gain was partly seed luck. H8 cannot separate these; the same recipe without the line loss, or a second D2 seed,
  would.
- The ordering/shape trade seen in F and H5 persists: varied FOV buys shape, the fixed-FOV mix buys ordering. No single
  run is best on both.

## 10. Train vs test drawings (domain shift, December 13)

Medians over 300 drawings per group at the model's 518 px input; ink = darker than 200/255. DifferSketching is the
selection split only. Script: scripts/domain_viewer.py (page with tiles and per-group ranges).

| Measure | DS novice | DS professional | OpenSketch | G-Objaverse design sketch | ABO design sketch | CAD2Sketch | Informative Drawings |
|---|---|---|---|---|---|---|---|
| Ink grey level (0 = black) | 41 | 41 | 157 | 146 | 147 | 159 | 152 |
| Ink off the object, % of ink | 5.5 | 2.8 | – | 25.4 | 18.0 | 1.9 | 0.0 |
| Drawing size, % of image side | 77 | 76 | 76 | 99.8 | 99.8 | 77 | 72 |
| Field of view, ° | 24.1 | 23.9 | – | 39.6 | 39.6 | 45.0 | 39.6 |
| True outline with ink within 3 px, % | 87 | 94 | – | 100 | 100 | 97 | 100 |
| Ink inside the object, % of ink | 49 | 49 | – | 31 | 35 | 59 | 50 |
| Stroke width, px | 3.7 | 3.8 | 1.5 | 3.0 | 3.0 | 2.4 | 2.2 |
| Connected ink pieces | 4 | 5 | 23 | 10 | 11 | 37 | 19 |

- **Pen darkness:** DifferSketching's stroke renders are near-black; every training source is light pencil, like OpenSketch.
- **Construction lines:** the procedural design sketches put 18–25% of their ink off the object, in scaffold and guide
  lines that reach the image edge. DifferSketching has none; OpenSketch has them. The two test sets pull opposite ways,
  so training should contain both (H7).
- **Field of view:** DifferSketching's fitted cameras are at 24°; only the varied-FOV renders (18–51°) cover that.
- **Outline:** training outlines are complete; novices leave 13% undrawn (H6's outline gaps give 81% covered).
- This corrects the cue-analysis note at the top: the training drawings are not free of off-object ink. The design
  sketches have far more of it than human sketches, as construction lines; only Informative Drawings and CAD2Sketch
  have almost none. H6's stray strokes therefore move off-object ink further from DifferSketching, not closer.

## 11. Does matching lines to the sketch track depth quality? (D1, December 13)

Lines (depth jumps > 3%, creases > 35°) were extracted from each predicted depth map and compared with the sketch's
ink, label-free, on the 1,030 selection sketches. Script: scripts/analysis/line_consistency.py.

| Depth map | Line/ink overlap F1 (3 px) | Mean line–ink distance, px |
|---|---|---|
| Pretrained VGGT | 0.21 | 11.6 |
| H2 final | 0.43 | 8.3 |
| Ground truth | 0.75 | 3.1 |

Across models the score moves with depth quality. Across sketches it does not: within H2, Spearman correlations of
the overlap scores with ordering, AbsRel and normal error are all |rho| ≤ 0.23 with mixed signs, and the sketches where
H2 gained most overlap over pretrained are not those where its depth improved most (|rho| ≤ 0.32, mostly wrong-signed).
Gradient calibration agrees: the line-consistency loss's gradient is nearly orthogonal to the depth loss's (cosine 0.04,
vs 0.37–0.61 for the normal, virtual-normal and ranking losses). Matching lines is necessary but far from sufficient,
so D2 is expected to help little.

## 12. Diffusion-redrawn sketches: alignment pilot (December 13)

200 G-Objaverse design sketches redrawn by Stable Diffusion 1.5 + ControlNet (20 steps, prompt for a rough beginner
pencil sketch), conditioned on the source drawing. Scored at 518 px after removing paper tone. Medians.
Script: scripts/analysis/diffusion_redraw.py.

| Setting | True feature lines with ink within 3 px | Ink within 3 px of the source drawing | Ink off the object |
|---|---|---|---|
| Source drawing | 99.5% | 100% | 24.6% |
| Line-art ControlNet, strength 1.0 | 98.3% | 94.5% | 22.7% |
| Line-art ControlNet, strength 0.7 | 97.9% | 81.7% | 27.7% |
| Scribble ControlNet, strength 1.0 | 87.4% | 46.2% | 44.0% |
| Scribble ControlNet, strength 0.7 | 80.8% | 42.2% | 46.7% |

Alignment and change trade off. Line-art at full strength keeps the lines but changes little beyond paper tone;
scribble changes the drawing by inventing geometry (more than half its ink is not in the source). Line-art at 0.7 is
the only usable setting: lines kept, about 18% new ink. The generator reproduces the construction lines it is given,
and outputs light pencil on grey paper, so it does not address either gap in section 10. Not pursued until H7
(dark ink, construction-line dropout) is in.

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
