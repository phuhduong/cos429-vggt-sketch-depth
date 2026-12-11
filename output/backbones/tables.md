| Model | Backbone trainable | Trainable params | Train time (min) | Val AbsRel | Order acc (%) | AbsRel (%) | Normal err (deg) | OpenSketch order acc (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vgg16_pretrained | yes | 15,233,345 | 21.54 | 5.93 | 63.65 | 6.40 | 38.50 | 61.72 |
| vgg16_random | yes | 15,233,345 | 14.07 | 6.17 | 58.84 | 6.52 | 38.14 | 53.26 |
| resnet50_pretrained | yes | 24,419,905 | 10.46 | 5.75 | 64.62 | 6.71 | 38.74 | 53.22 |
| dinov2_vits14_frozen | no (frozen) | 485,889 | 8.02 | 5.05 | 70.01 | 5.80 | 37.98 | 70.86 |
| flat GT-median plane (baseline) | -- | 0 | -- | -- | 0.00 | 6.62 | -- | -- |

Conventions: single Informative-Drawings sketch (view 00000) at 518 px; ordering accuracy on 20k fixed reference pairs; AbsRel after reference-median scale alignment (oracle scale); normals derived from depth with reference intrinsics. OpenSketch: landmark depth ordering, drawings averaged within design then 12 designs equally; sparse fitted-camera labels. DINOv2 backbone frozen (decoder only); VGG/ResNet trained end-to-end. 210 development test objects; validation selects checkpoints.
