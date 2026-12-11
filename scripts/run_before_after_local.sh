#!/bin/zsh
# Score every backbone config BEFORE training (step 0) on the test split, validation split and OpenSketch.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
DEVICE=${DEVICE:-mps}
for c in vgg16_pretrained vgg16_random resnet50_pretrained dinov2_vits14_frozen; do
  d=runs/backbones-init/$c
  echo "=== INIT $c $(date -u +%FT%TZ)"
  [[ -f $d/init.pt ]] || python scripts/save_initial_checkpoint.py --config configs/backbones/$c.json --out $d
  [[ -f $d/eval/results.json ]] || python scripts/eval_backbone.py --checkpoint $d/init.pt --out $d/eval --device $DEVICE
  [[ -f $d/eval-validation/results.json ]] || python scripts/eval_backbone.py --checkpoint $d/init.pt --out $d/eval-validation --split validation --device $DEVICE
  [[ -f $d/opensketch/results.json ]] || python scripts/benchmark_opensketch.py --backbone-checkpoint $d/init.pt --device $DEVICE --out $d/opensketch
done
echo "=== DONE $(date -u +%FT%TZ)"
