# Multi-POV depth from sketches: independent vs fused views

Inputs: 1, 2 or 4 Informative-Drawings sketches of the same G-Objaverse test object (210 objects; views in dataset order 00000, 00003, 00001, 00002). **independent** = the trained single-view model run on each view separately. **fused** = MultiViewDepthNet: shared backbone per view, two layers of alternating frame (within-view) / global (across-view) self-attention over the backbone's patch tokens, shared conv decoder. View-0 metrics are directly comparable with the single-view tables. Consistency: predicted depth of view a warped into view b with the GT cameras and compared with the prediction there (median relative error, % of pixels within 2%); *shared* uses one scale fitted on view 0 for all views, *per-view* aligns each view to its own GT first; *GT* is the same check on the reference depths (ceiling).

| Model | Mode | Views | Trainable params | Order acc view 0 (%) | Order acc mean over views (%) | AbsRel view 0 (%) | AbsRel mean (%) | Consistency shared: med err % / within 2% | Consistency per-view: med err % / within 2% | GT: med err % / within 2% |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| VGG-16 (ImageNet) | independent | 1 | 15,233,345 | 63.7 | 63.7 | 6.40 | 6.40 | -- | -- | -- |
| VGG-16 (ImageNet) | independent | 2 | 15,233,345 | 63.7 | 65.8 | 6.40 | 6.46 | 2.8 / 53.1 | 3.4 / 49.7 | 0.1 / 98.3 |
| VGG-16 (ImageNet) | independent | 4 | 15,233,345 | 63.7 | 67.7 | 6.40 | 6.50 | 2.0 / 64.3 | 2.2 / 63.9 | 0.1 / 98.7 |
| VGG-16 (random) | independent | 1 | 15,233,345 | 58.8 | 58.8 | 6.52 | 6.52 | -- | -- | -- |
| VGG-16 (random) | independent | 2 | 15,233,345 | 58.8 | 61.2 | 6.52 | 6.72 | 3.1 / 51.3 | 3.6 / 48.6 | 0.1 / 98.3 |
| VGG-16 (random) | independent | 4 | 15,233,345 | 58.8 | 63.1 | 6.52 | 6.84 | 1.9 / 67.4 | 2.1 / 67.5 | 0.1 / 98.7 |
| ResNet-50 (ImageNet) | independent | 1 | 24,419,905 | 64.6 | 64.6 | 6.71 | 6.71 | -- | -- | -- |
| ResNet-50 (ImageNet) | independent | 2 | 24,419,905 | 64.6 | 67.2 | 6.71 | 6.64 | 3.1 / 52.4 | 3.6 / 50.2 | 0.1 / 98.3 |
| ResNet-50 (ImageNet) | independent | 4 | 24,419,905 | 64.6 | 68.9 | 6.71 | 6.60 | 2.2 / 63.4 | 2.4 / 62.7 | 0.1 / 98.7 |
| DINOv2 ViT-S/14 (frozen) | independent | 1 | 485,889 | 70.0 | 70.0 | 5.80 | 5.80 | -- | -- | -- |
| DINOv2 ViT-S/14 (frozen) | independent | 2 | 485,889 | 70.0 | 73.1 | 5.80 | 5.73 | 2.9 / 54.2 | 2.8 / 55.8 | 0.1 / 98.3 |
| DINOv2 ViT-S/14 (frozen) | independent | 4 | 485,889 | 70.0 | 74.4 | 5.80 | 5.77 | 2.3 / 64.0 | 2.0 / 66.0 | 0.1 / 98.7 |
| VGG-16 (ImageNet) + view fusion | fused | 1 | 18,459,201 | 64.9 | 64.9 | 6.31 | 6.31 | -- | -- | -- |
| VGG-16 (ImageNet) + view fusion | fused | 2 | 18,459,201 | 65.9 | 68.1 | 6.27 | 6.28 | 2.8 / 53.1 | 3.3 / 50.3 | 0.1 / 98.3 |
| VGG-16 (ImageNet) + view fusion | fused | 4 | 18,459,201 | 66.0 | 70.0 | 6.27 | 6.23 | 2.1 / 63.7 | 2.2 / 63.1 | 0.1 / 98.7 |
| DINOv2 ViT-S/14 (frozen) + view fusion | fused | 1 | 3,711,745 | 71.2 | 71.2 | 5.77 | 5.77 | -- | -- | -- |
| DINOv2 ViT-S/14 (frozen) + view fusion | fused | 2 | 3,711,745 | 72.3 | 75.5 | 5.70 | 5.47 | 2.8 / 55.8 | 2.8 / 56.7 | 0.1 / 98.3 |
| DINOv2 ViT-S/14 (frozen) + view fusion | fused | 4 | 3,711,745 | 72.3 | 77.0 | 5.70 | 5.42 | 2.0 / 66.7 | 1.9 / 68.0 | 0.1 / 98.7 |
