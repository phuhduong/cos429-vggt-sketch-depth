# Sketch-data experiments (exported 2026-12-11T03:26:25-0500)

Finished arms; deltas vs pretrained in parentheses. DS = DifferSketching (sel = selection split, hel = held-out), OS = OpenSketch, in-dom = in-domain test set. Ordering in %, normals in degrees.

| arm | DS depth sel order | DS depth hel order | DS depth sel absrel | DS depth sel normal | DS point sel order | OS v1 order | OS v2 order | in-dom absrel | in-dom normal |
|---|---|---|---|---|---|---|---|---|---|
| pretrained | 72.81 | 72.59 | 0.0307 | 33.97 | 71.76 | 79.39 | 74.17 | 0.0466 | 24.95 |
| E1 | 74.34 (+1.53) | 74.49 (+1.90) | 0.0453 (+0.0146) | 37.86 (+3.90) | 74.14 (+2.38) | 70.02 (-9.38) | 64.97 (-9.20) | 0.0517 (+0.0051) | 26.65 (+1.70) |
| E2 | 74.78 (+1.98) | 74.46 (+1.86) | 0.0517 (+0.0210) | 37.49 (+3.52) | 75.24 (+3.48) | 65.52 (-13.87) | 61.28 (-12.89) | 0.0553 (+0.0087) | 27.44 (+2.49) |

## Scored training checkpoints (DifferSketching selection split, depth head)

| arm | step | ordering | AbsRel | normal error |
|---|---|---|---|---|
| E3 | 20000 | 80.85 | 0.0308 | 31.15 |
| E3 | 30000 | 81.26 | 0.0301 | 31.11 |
| E4 | 10000 | 81.04 | 0.0403 | 32.10 |
| E5 | 24352 | 81.01 | 0.0358 | 31.27 |

## Mid-training peeks (DifferSketching selection split, depth head)

| arm | step | ordering | AbsRel | normal error |
|---|---|---|---|---|
| E1 | 17910 | 75.39 | 0.0404 | 36.57 |
| E2 | 3980 | 75.26 | 0.0441 | 31.97 |
| E2 | 23880 | 77.32 | 0.0519 | 36.90 |
| E3 | 10000 | 80.66 | 0.0339 | 32.43 |
| E3 | 20000 | 80.80 | 0.0308 | 31.15 |
