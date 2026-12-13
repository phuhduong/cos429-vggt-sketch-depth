# Future plans

Ideas we've discussed but aren't running now, with why each is deferred. Planned and running work lives in
`docs/sketch-data-experiments.md` and `results/advisor-tables-2026-12-11.md`.

## Data and augmentation

1. **Diffusion-generated sketches.** Turn renders into human-like drawings with an image-to-image diffusion model
   conditioned on our feature lines or true depth (ControlNet-style lineart/scribble conditioning), to close the gap
   between clean procedural lines and human strokes.
   - Cost: ~1–2 s per image on a GPU, so ~15–20 GPU-hours for 40k views.
   - Main risk: the model may move, add or drop lines, so a drawing no longer matches its depth labels. It needs an
     alignment check, e.g. edge overlap with the true silhouette and creases, before training.
   - Deferred until the cheaper augmentations (G series) show how much drawing variety matters.
   - Pilot (December 13, results section 12): line-art ControlNet at strength 0.7 stays aligned and adds ~18% new
     ink; scribble ControlNet invents geometry. The output is light pencil with the source's construction lines, so
     it does not close the pen-darkness or construction-line gaps (results section 10). On hold until H7 is in.
   - Diffusion as a loss (D3: depth-conditioned generator, one-step denoising loss on the input sketch): not
     started. D1 found line agreement barely tracks depth error per sketch; run only if D2 beats both H1 seeds.
2. **More objects and more views together.** 20k objects (E12) × 12 views (E11) is ~240k views and ~600k downloaded
   files. G-Objaverse's server throttles large downloads, so do this only if both E11 and E12 help on their own.
   Update (December 12): both did (held-out ordering +1.75 and +1.15 over E3, significant), so this is now justified.
   Prefer views spread around the object over more bunched views (V2 vs E3 finding in the results tables).
3. **Real photo depth (NYU Depth V2 through Informative Drawings), E10.** Scene-level data next to our object-level
   test sets. If tried, use two mixing ratios (~15% and ~40%) to see whether more helps or hurts.
4. **CAD-modelling construction lines:** run the CAD2Sketch code on real CAD models (ABC / DeepCAD), with a stroke
   model that doesn't copy OpenSketch strokes. These are the most designer-like construction lines possible. Needs
   Onshape access and their pipeline.

## Training

5. **Multi-view training on the new data:** E3's recipe with mixed 1- and 2-view inputs (`views: "mixed"`, already
   supported with pair geometry checks). Every E/A/F/G/V/H arm so far trains on one view at a time: "views per object"
   in the V arms means how many camera angles each object has to choose from, one per sample, not VGGT's multi-view
   input. Combining views is VGGT's main strength.
   - Evidence so far (first ablation, 500 objects, depth head only, 2,500 updates): mixed-view training did not hurt
     single-sketch input. Synthetic ordering 82.1 vs 82.0–82.4 over three single-view seeds, normals 26.9° vs
     26.1–29.0°, same AbsRel; OpenSketch 78.6 vs 79.2–79.3 (12 designs, so weak evidence, but the wrong direction).
   - Upside is mostly for two-sketch input: synthetic ordering rises from ~82 to ~89 with a second view, but OpenSketch
     doesn't move (79.3 → 79.4), and designers usually provide one drawing.
   - Open risk: with the aggregator trainable (as in all current runs), pair training could teach it to rely on the
     second view and cost single-view accuracy. Untested.
   - Test: H2's recipe with `views: "mixed"`, scored single-view on DifferSketching against H2 (~10 GPU-hours). A
     multi-view benchmark would be needed to measure the upside on human sketches.
6. **Combine the losses that helped:** A1 (multi-scale depth-normal; −1.2° normals, significant) with the best data and
   augmentation recipe. A4 (camera head) only if a second seed confirms its +0.37 ordering gain.
7. **Second seeds** for the arms we draw conclusions from, to measure run-to-run variation directly.
8. **Stopping point:** DifferSketching ordering peaks at 20k–30k updates while OpenSketch keeps improving to 50k.
   Decide which benchmark sets the stopping rule, or report both.

## Evaluation

9. **Fair backbone baseline:** train the teammate's VGG / ResNet / DINOv2 models on E3's data (design sketches, 10k
   objects) and score them on DifferSketching, so the backbone comparison is controlled.
10. **ProSketch-3D / AmateurSketch-3D:** an extra human-sketch test set (chairs and lamps, needs ShapeNet access).
11. **Domain-shift measurements:** quantify training-vs-test differences (categories, viewpoint, object framing, ink
    coverage, line thickness, novice vs professional) to choose further augmentations.

## Dropped

- **Smooth warping of the sketch only** (to mimic novices' perspective errors): it deliberately misaligns the drawing
  and its depth labels. Replaced by camera-rotation homographies, which change the drawing and recompute the depth
  exactly.
