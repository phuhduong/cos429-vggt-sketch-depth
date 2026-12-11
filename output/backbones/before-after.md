# Backbone depth-from-sketch: accuracy before vs after post-training

Inputs: G-Objaverse renders converted to line drawings by the Informative Drawings generator (contour_style, 512 px). **Before** = step 0: the backbone at its configured initialisation plus the randomly initialised depth decoder (same seed as training). **After** = `best.pt` after 10 epochs (630 optimizer steps), checkpoint chosen on the 20 validation objects. Test = 210 held-out objects, view 00000. OpenSketch = 105 real human drawings of 12 designs, landmark depth ordering (design-macro accuracy).

Chance level for depth-order accuracy is 50%; the flat GT-median plane scores 0% ordering (all ties) and 6.62% AbsRel.

| Model | Trainable params | G-Objaverse sketch order acc (%) before → after | AbsRel (%) before → after (lower better) | Normal err (deg) before → after | OpenSketch order acc (%) before → after |
|---|---:|---|---|---|---|
| VGG-16 (ImageNet init) | 15,233,345 | 52.6 → 63.7 (+11.1) | 6.61 → 6.40 (-0.2) | 38.7 → 38.5 (-0.2) | 50.7 → 61.7 (+11.0) |
| VGG-16 (random init) | 15,233,345 | 52.4 → 58.8 (+6.5) | 6.61 → 6.52 (-0.1) | 37.9 → 38.1 (+0.2) | 50.2 → 53.3 (+3.0) |
| ResNet-50 (ImageNet init) | 24,419,905 | 51.9 → 64.6 (+12.7) | 6.64 → 6.71 (+0.1) | 41.3 → 38.7 (-2.5) | 48.5 → 53.2 (+4.7) |
| DINOv2 ViT-S/14 (frozen) + decoder | 485,889 | 52.4 → 70.0 (+17.6) | 6.73 → 5.80 (-0.9) | 49.5 → 38.0 (-11.5) | 45.1 → 70.9 (+25.8) |

## Validation depth-order accuracy (%) by epoch (20 validation objects; epoch 0 = untrained)

| Model | ep 0 | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 | ep 6 | ep 7 | ep 8 | ep 9 | ep 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VGG-16 (ImageNet init) | 52.6 | 63.1 | 64.0 | 65.7 | 67.3 | 67.1 | 67.2 | 66.7 | 67.5 | 66.8 | 66.9 |
| VGG-16 (random init) | 53.2 | 48.3 | 50.7 | 57.7 | 59.2 | 62.2 | 63.5 | 64.5 | 64.2 | 65.1 | 65.0 |
| ResNet-50 (ImageNet init) | 53.7 | 64.5 | 65.1 | 66.4 | 69.3 | 68.5 | 71.9 | 71.2 | 71.5 | 72.0 | 71.7 |
| DINOv2 ViT-S/14 (frozen) + decoder | 56.3 | 71.8 | 74.2 | 76.5 | 77.6 | 77.6 | 77.2 | 77.8 | 77.8 | 77.9 | 78.0 |
