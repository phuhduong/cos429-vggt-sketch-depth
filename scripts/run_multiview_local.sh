#!/bin/zsh
# Multi-POV pipeline on Apple MPS:
#  1. independent multi-view evaluation (2 and 4 views) of the four trained single-view models
#  2. train the fused multi-view models (VGG-16 pretrained, DINOv2 frozen) and evaluate them with 1, 2 and 4 views
#  3. report
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
DEVICE=${DEVICE:-mps}
STAGE=${1:-all}
if [[ $STAGE == all || $STAGE == independent ]]; then
  for r in runs/backbones/*/; do
    r=${r%/}; [[ -f "$r/best.pt" ]] || continue
    for v in 2 4; do
      echo "=== INDEPENDENT $r views=$v $(date -u +%FT%TZ)"
      [[ -f "$r/eval-mv$v/results.json" ]] || python scripts/eval_multiview.py --checkpoint "$r/best.pt" --views $v --out "$r/eval-mv$v" --device "$DEVICE"
    done
  done
fi
if [[ $STAGE == all || $STAGE == fused ]]; then
  for c in mv_dinov2_vits14_frozen mv_vgg16_pretrained; do
    echo "=== TRAIN $c $(date -u +%FT%TZ)"
    python scripts/train_multiview.py --config configs/multiview/$c.json --device "$DEVICE"
  done
  for r in runs/multiview/*/; do
    r=${r%/}; [[ -f "$r/best.pt" ]] || continue
    for v in 1 2 4; do
      echo "=== FUSED $r views=$v $(date -u +%FT%TZ)"
      [[ -f "$r/eval-mv$v/results.json" ]] || python scripts/eval_multiview.py --checkpoint "$r/best.pt" --views $v --out "$r/eval-mv$v" --device "$DEVICE"
    done
    echo "=== OPENSKETCH $r $(date -u +%FT%TZ)"
  done
fi
echo "=== DONE $STAGE $(date -u +%FT%TZ)"
