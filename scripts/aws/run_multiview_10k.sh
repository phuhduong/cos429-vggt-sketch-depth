#!/bin/bash
# Multi-view fusion on the 10k design-sketch set, one GPU: train fused DINOv2 + VGG-16, eval fused at 1/2/4 views,
# eval the 10k single-view checkpoints independently at 2/4 views, report. Run from the staged tree (~/mv10k).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD
PY=${PY:-$HOME/vggt-benchmark/.venv/bin/python}
RUNS=runs/multiview-10k; mkdir -p logs "$RUNS"
for c in mv_dinov2_vits14_frozen mv_vgg16_pretrained; do
  echo "=== TRAIN $c $(date -u +%FT%TZ)"
  $PY scripts/train_multiview.py --config configs/multiview-10k/$c.json --runs "$RUNS" --device cuda --workers 8
done
for r in "$RUNS"/*/; do
  r=${r%/}; [[ -f "$r/best.pt" ]] || continue
  for v in 1 2 4; do
    echo "=== FUSED $r views=$v $(date -u +%FT%TZ)"
    [[ -f "$r/eval-mv$v/results.json" ]] || $PY scripts/eval_multiview.py --checkpoint "$r/best.pt" --views $v --out "$r/eval-mv$v" --device cuda
  done
done
for r in runs/backbones-10k/*/; do
  r=${r%/}; [[ -f "$r/best.pt" ]] || continue
  for v in 2 4; do
    echo "=== INDEPENDENT $r views=$v $(date -u +%FT%TZ)"
    [[ -f "$r/eval-mv$v/results.json" ]] || $PY scripts/eval_multiview.py --checkpoint "$r/best.pt" --views $v --out "$r/eval-mv$v" --device cuda
  done
done
echo "=== REPORT $(date -u +%FT%TZ)"
$PY scripts/report_multiview.py --runs runs/backbones-10k --multiview "$RUNS" --out output/multiview-10k
echo "=== DONE $(date -u +%FT%TZ)"
