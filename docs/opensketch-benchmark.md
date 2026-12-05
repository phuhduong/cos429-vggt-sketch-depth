# OpenSketch benchmark

Use OpenSketch to test whether fine-tuning VGGT improves depth ordering on
hand-drawn sketches and whether a second view improves the estimate for the
first sketch. Run the original VGGT-1B model to establish the baseline.

## Benchmark data

Use the concept sketch PNGs from both OpenSketch viewpoint archives. Match
sketches of the same object drawn by the same designer. Expect 105 pairs across
12 objects. Use the published landmarks and camera fits to score the drawings.
Reserve OpenSketch for evaluation. [OpenSketch sketches] and
[camera and landmark annotations]

## Comparison

Call the first sketch **A** and the second **B**. Score A in every run using the
same preprocessing and landmark pairs. This isolates the effect of adding B.

| Model                        | One-view input | Two-view input |
| ---------------------------- | -------------- | -------------- |
| Original `facebook/VGGT-1B`  | A              | A and B        |
| Fine-tuned VGGT-1B           | A              | A and B        |

## Scoring

Use camera-axis depth from the annotated 3D landmarks to determine which point
is closer. Score landmarks within the image that have valid, positive depths.
Both estimated camera fits must agree on the order and show a depth gap of at
least 1% of the median valid landmark depth in each fit. Record the sketch and
landmark pairs and any exclusions before running the models.

Score each sketch by the fraction of landmark pairs VGGT orders correctly. Count
ties and invalid predictions as incorrect. Average the sketch scores for each
object, then give every object equal weight in the overall score. Report the
effect of adding B for each model and the effect of fine-tuning at each view
count, both in percentage points.

## Acceptance criteria

- One documented command runs the original VGGT-1B baseline. It also accepts a
  fine-tuned checkpoint containing the full weights for the VGGT-1B architecture.
- Landmark overlays show that the evaluated coordinates still align with A
  after preprocessing.
- Each evaluation reports scores for one and two views, with results by object,
  landmark pair counts, and side-by-side examples.

[OpenSketch sketches]: https://repo-sam.inria.fr/d3/OpenSketch/Data/sketches/downloads.html
[camera and landmark annotations]: https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html
