# G-Objaverse training and evaluation

Fine-tune one VGGT-1B model on synthetic sketches of everyday objects. Compare
its depth estimates with the original model on held-out G-Objaverse objects.

## Training data

Turn rendered views from G-Objaverse's `Daily-Used` category into clean contour
drawings that emphasize silhouettes and shape boundaries. Training sketches may
include light stroke variation. Train against the matching depth maps using
valid foreground pixels. Include both single sketches and pairs showing the
same object from different viewpoints. [G-Objaverse release]

Keep all views of an object in the same split so the validation and test sets
measure generalization to held-out shapes. Record the training, validation, and
test object lists and the ordered viewpoint pairs for validation and test. Use
the same base sketch generation and depth alignment throughout.

## Fine-tuning

Start from the original `facebook/VGGT-1B` weights and use VGGT's depth
objective. Make the trainable modules configurable, with only the depth head
trainable by default. Choose the checkpoint with the lowest mean synthetic
validation error across the one-view and two-view conditions. Export the full
weights for the VGGT-1B architecture along with the run settings and split
membership. [VGGT training guide]

## Held-out synthetic evaluation

For each test object, run original and fine-tuned VGGT on the first sketch alone
and on the pair. In each run, score the same foreground pixels on the first
view. Scale the predicted depths so their median matches the reference median
over those pixels, then measure absolute relative error. Give each object equal
weight in the overall score. Apply this scoring rule to synthetic validation as
well.

## Acceptance criteria

- Object splits are disjoint and validation and test inputs are repeatable.
  Sketches and depth maps align on samples from the release.
- With the default configuration, training with one or two views updates only
  the depth head.
- The exported checkpoint loads into the original VGGT-1B architecture. The
  synthetic report includes one-view and two-view scores for both models and the
  number of objects scored.

[G-Objaverse release]: https://huggingface.co/datasets/3DAIGC/gobjaverse
[VGGT training guide]: https://github.com/facebookresearch/vggt/blob/main/training/README.md
