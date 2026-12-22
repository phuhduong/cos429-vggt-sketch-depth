# cos429-vggt-sketch-depth

We test whether fine-tuning VGGT on synthetic sketches improves its depth
estimates on hand-drawn object sketches. We also test how much a second view of
the same object helps.

Code was generated using AI assistants (Claude & ChatGPT), but system and experiment design was collaborative/ourselves.

## Design specs

1. [OpenSketch benchmark](docs/opensketch-benchmark.md)
2. [G-Objaverse training and evaluation](docs/gobjaverse-training.md)

## Poster

[LaTeX source](docs/poster/main.tex) · [Build instructions](docs/poster/#build-the-poster) · [Figures and plotting code](docs/poster/)

## Run the pipeline

See [pipeline setup, training, evaluation, W&B and AWS instructions](docs/pipeline.md).

See [shape diagnostics, real-drawing baseline and adaptation pilot](docs/shape-audit.md)
for the follow-up to the 250-object evaluation.

See [the ten-condition geometry suite](docs/geometry-suite.md) for the 500/1,000-object
adaptation queue, camera diagnostics, original-image projections and PDF reports.

```bash
source .venv/bin/activate
streamlit run app.py
```

The browser UI is served at http://127.0.0.1:8501. Initial data lives in
`data/datasets/pilot20-overfit-v1`; it is an all-train sanity check, not a held-out
benchmark. Raw data, model downloads and experiment outputs are ignored by Git;
small dataset-version CSVs and metadata are retained for version control.

Implementation and verification code were generated with AI assistance.
