#!/bin/zsh
# Sequential local run of the four backbone baselines on Apple MPS, then evaluation and report.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
RUNS=${RUNS:-runs/backbones}
DEVICE=${DEVICE:-mps}
WORKERS=${WORKERS:-4}
mkdir -p logs "$RUNS"
for c in vgg16_pretrained vgg16_random resnet50_pretrained dinov2_vits14_frozen; do
  echo "=== TRAIN $c $(date -u +%FT%TZ)"
  python scripts/train_backbone.py --config configs/backbones/$c.json --runs "$RUNS" --device "$DEVICE" --workers "$WORKERS"
done
for r in "$RUNS"/*/; do
  r=${r%/}
  [[ -f "$r/best.pt" ]] || continue
  echo "=== EVAL $r $(date -u +%FT%TZ)"
  [[ -f "$r/eval/results.json" ]] || python scripts/eval_backbone.py --checkpoint "$r/best.pt" --out "$r/eval" --device "$DEVICE"
  [[ -f "$r/opensketch/results.json" ]] || python scripts/benchmark_opensketch.py --backbone-checkpoint "$r/best.pt" --device "$DEVICE" --out "$r/opensketch"
done
echo "=== REPORT $(date -u +%FT%TZ)"
python scripts/report_backbones.py --runs "$RUNS" --out output/backbones
echo "=== DONE $(date -u +%FT%TZ)"
