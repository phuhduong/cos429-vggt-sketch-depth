# Estimating Depth from Hand-Drawn Sketches

[Download all seven figures as a PDF](figures/figures.pdf) or select an image below for its full-size PNG. Page numbers in this PDF match the figure numbers on the COS 429 poster. The [experiment summary][experiments] describes the runs at the revision used for the poster.

## Build the poster

[main.tex](main.tex) builds the complete 36 × 24 inch poster. The [assets](assets/) directory contains every graphic it needs. You can compile the poster without running Python or downloading the datasets.

From the repository root, use a TeX Live installation with XeLaTeX, latexmk, beamerposter, Raleway and Lato.

```sh
cd docs/poster
latexmk -xelatex -no-shell-escape -halt-on-error -outdir=../../build/poster main.tex
```

The PDF is written to `build/poster/main.pdf` at the repository root. For Overleaf, upload the contents of this directory, keep the assets subdirectory intact, select [main.tex](main.tex) as the main document and choose XeLaTeX.

- Edit the text, tables and captions in [poster-content.tex](poster-content.tex).
- Adjust the columns, typography, references and image crops in [poster-layout.tex](poster-layout.tex).
- Change which plot pages appear in [poster-figures.tex](poster-figures.tex).

The poster uses Qihong Li’s Princeton template, based on Anish Athalye’s [Gemini theme](https://github.com/anishathalye/gemini). The [theme](beamerthemegemini.sty), [Princeton colors](beamercolorthemeprinceton.sty) and [MIT license](Gemini-LICENSE.md) are included here.

## 1. Predicted depth on two drawings of a vacuum cleaner

![Two freehand drawings with near landmarks in yellow and far landmarks in purple](figures/fig-1.png)

One artist drew both views. VGGT run F3 saw each sketch separately. Each view has its own color scale. The dots show predicted depths at 15 and 19 annotated points.

The [original drawings](data/) come from [OpenSketch](https://repo-sam.inria.fr/d3/OpenSketch/) (Gryaditskaya et al., 2019), Professional1, vacuum cleaner. [Landmark records](data/landmarks.json) pair image coordinates with the saved predictions for [view 1][os1] and [view 2][os2].

## 2. Synthetic sketches and drawing variations

![G-Objaverse drawing, redraw, hatching, an ABO chair and a CAD2Sketch example](figures/fig-2.png)

The first three panels show the same [G-Objaverse](https://aigc3d.github.io/gobjaverse/) training object (`00116695e48c49de967cccd4b9b7455a`, view 00000). We regenerated the sketches from its geometry. The [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) chair illustrates the same procedure on a test object. The last example comes from [Hähnlein et al., CAD2Sketch, Fig. 20](https://repo-sam.inria.fr/d3/cad2sketch/cad2sketch_paper.pdf). The [unlabeled strip](assets/training-examples.png) is the image used in the poster.

## 3. Registration and reference depth

![The render, original sketch, aligned sketch and fitted reference depth for Bumps](figures/fig-3.png)

Registration widens the base in this [DifferSketching](https://chufengxiao.github.io/DifferSketching/) example (Xiao et al., 2022, Bumps, novice 25). The model saw the registered drawing. We rendered reference depth from the fitted camera.

[Render](assets/bumps-render.png) · [Original drawing](assets/bumps-original.png) · [Registered drawing](assets/bumps-registered.png) · [Reference depth](assets/b-depth.png)

## 4. Depth ordering and surface normals

![Ordering accuracy versus normal error for 39 models and five paired comparisons against the G-Objaverse run](figures/fig-4.png)

The left panel shows pretrained VGGT and 38 final checkpoints. Ordering uses 81 held-out objects and normal error uses 83. The right panel compares each change with the G-Objaverse baseline (E3). The 95% intervals use 20,000 paired resamples of objects. They do not measure variation across training seeds.

[Model scores](data/final_scores.csv) · [Paired comparisons in percentage points](data/ablation.csv)

## 5. Losses over 50,000 training steps

![Depth regression, gradient and line losses for seven training runs](figures/fig-5.png)

Each point averages ten consecutive 100-step windows from the [training logs][logs]. Only D2 and H8 used line loss. The training sets differ, so the lowest training loss need not correspond to the best held-out score.

## 6. How a second input changes ordering accuracy

![Changes for each model and target drawing, separately for the depth and point heads](figures/fig-6.png)

Each dot reports the change on the same target drawing after adding a second view. The counts include pretrained VGGT and 18 fine-tuned models with matched evaluations. D2 and H8 had no OpenSketch scores in this snapshot.

In [the score table](data/final_scores.csv), `held_depth`, `hel_norm_depth` and `hel_abs_depth` give registered ordering (%), normal error (degrees) and AbsRel (%). The remaining columns give ordering accuracy (%) on synthetic objects (`syn`) and OpenSketch views 1 and 2 (`osA`, `osB`). The suffix counts input views. A blank means the model falls outside the matched comparison.

## 7. Depth predictions from smaller models

![Cylinder drawing, reference depth and predictions from two VGG-16 models, ResNet-50 and DINOv2](figures/fig-7.png)

All four predictions miss the far rim of the cylinder. The maps share a mask and a depth scale. The [original grid](assets/depth-grid.png) matches the [backbone experiment output][grid]. The poster changes the order of the two VGG columns to match its table.

## Rebuild the figures

The [four-page plot file](assets/sketch-results.pdf) is the exact Matplotlib PDF used in Overleaf. Its pages supply figures 1, 4, 5 and 6. [figures.tex](figures.tex) assembles those pages and the three image rows into the seven-page PDF. The [Princeton logo](assets/princeton-logo.png) belongs to the poster header and comes from the Princeton poster template.

To rebuild the seven pages and PNGs from the saved assets, run these commands from the repository root with XeLaTeX, the standalone class, Lato and Poppler installed.

```sh
cd docs/poster
mkdir -p ../../build/poster
xelatex -no-shell-escape -halt-on-error -output-directory=../../build/poster figures.tex
cp ../../build/poster/figures.pdf figures/figures.pdf
pdftoppm -r 180 -png figures/figures.pdf figures/fig
```

To redraw the plots after changing the data, run [plots.py](plots.py) before the commands above. The following commands use an isolated environment from the repository root. The poster used Python 3.14, NumPy 2.5.4 and Matplotlib 3.11.2. No checkpoints or training hardware are required.

```sh
python3.14 -m venv build/poster-env
build/poster-env/bin/python -m pip install numpy==2.5.4 matplotlib==3.11.2
build/poster-env/bin/python docs/poster/plots.py
```

[experiments]: https://github.com/phuhduong/cos429-vggt-sketch-depth/blob/970214e93920cc9e84ffc9ef597a76e4f2f46950/EXPERIMENTS.md
[os1]: https://github.com/phuhduong/cos429-vggt-sketch-depth/blob/970214e93920cc9e84ffc9ef597a76e4f2f46950/results/modal/F3-opensketch-v1.json
[os2]: https://github.com/phuhduong/cos429-vggt-sketch-depth/blob/970214e93920cc9e84ffc9ef597a76e4f2f46950/results/modal/F3-opensketch-v2.json
[logs]: https://github.com/phuhduong/cos429-vggt-sketch-depth/tree/970214e93920cc9e84ffc9ef597a76e4f2f46950/results/training-curves
[grid]: https://github.com/phuhduong/cos429-vggt-sketch-depth/blob/970214e93920cc9e84ffc9ef597a76e4f2f46950/output/backbones/qualitative-grid.png

## New figures for the experiment panels (December 14)

These are built from training data by `scripts/poster/make_figures.py`; none uses a model prediction. Depth colours match the other figures (yellow near, purple far). Tables and loss equations for the same panels are in [new-panels.tex](new-panels.tex).

| File in `assets/` | Shows | Panel |
|---|---|---|
| `new-depth-points-normals.png` | One sketch with its depth map, point map and surface normals | Left: what the model predicts |
| `new-sources.png` | A training sketch and its depth label from G-Objaverse, Amazon Berkeley Objects and CAD2Sketch | Data variety |
| `new-training-views.png` | Camera positions and sketches for 4 neighbouring views and for spread views of one object | Views |
| `new-views-chart.png`, `.pdf` | Ordering and normal error against spread views per object (V2, V5, E11, V20) | Views |
| `new-multiview-input.png` | Several sketches of one object entering VGGT together, one depth map out per sketch. The depth maps drawn are reference labels, not predictions | Views |
| `new-fov-strip.png` | One ABO mesh from one direction at 15°, 28°, 42° and 55°, with the camera moved so the object stays the same size | Views (field of view) |
| `new-augmentations.png` | One sketch under each of the seven augmentations (`-with-depth` adds the depth label after each) | Augmentations |
| `new-training-losses.png`, `.pdf` | Depth, depth-gradient and line losses for seven runs; CSVs in `results/training-curves/` | Right: training curves |

The G-Objaverse object is the one already used in figure 2. The field-of-view strip needs Blender: `blender -b --factory-startup --python scripts/poster/fov_strip_blender.py -- MESH OUT.npz 15 28 42 55`, then `make_figures.py --only fov --fov-npz OUT.npz`.

## Version 2 of the poster (December 14)

`main-v2.tex` builds a reorganised poster from `poster-content-v2.tex`; `main.tex` and `poster-content.tex` are unchanged. It uses the same layout, theme and figure files, plus the `new-*.png` assets.

- Left: the problem, encoders pretrained on photographs, VGGT and its outputs, the evaluation data.
- Middle: one mini panel per experiment series (sources, views and cameras, augmentations, losses), each with a figure and a table.
- Right: the stacked results table, training curves, freehand sketches, conclusions.

`poster-v2-preview.pdf` is a local build. Column heights are 1379, 1398 and 1326 of 1407pt; the log prints one `height ... cols` line per column, so keep each under 1407pt when editing.

To build: on Overleaf, upload this folder, set the compiler to XeLaTeX and the main document to `main-v2.tex`. Locally, `tectonic main-v2.tex` works if Raleway and Lato are available; Tectonic's bundle names the Raleway italic files differently from the theme, so the preview was built with the two italic entries removed from `beamerthemegemini.sty` in a scratch copy (the poster uses no Raleway italics).
