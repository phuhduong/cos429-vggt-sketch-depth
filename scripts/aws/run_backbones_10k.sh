#!/bin/bash
# Four backbone baselines on the 10k G-Objaverse design-sketch dataset, one L40S, then eval + OpenSketch + report.
# Needs branch worktree-fov-loss-ablations (its loader reads the dataset's drawing cache when input_mode is "canny").
# Usage: nohup bash scripts/aws/run_backbones_10k.sh > logs/backbones-10k.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD
RUNS=runs/backbones-10k; mkdir -p logs "$RUNS"
for c in dinov2_vits14_frozen vgg16_pretrained vgg16_random resnet50_pretrained; do
  echo "=== TRAIN $c $(date -u +%FT%TZ)"
  python scripts/train_backbone.py --config configs/backbones-10k/$c.json --runs "$RUNS" --device cuda
done
for r in "$RUNS"/*/; do
  r=${r%/}; [[ -f "$r/best.pt" ]] || continue
  echo "=== EVAL $r $(date -u +%FT%TZ)"
  [[ -f "$r/eval/results.json" ]] || python scripts/eval_backbone.py --checkpoint "$r/best.pt" --out "$r/eval" --device cuda
  [[ -f "$r/opensketch/results.json" ]] || python scripts/benchmark_opensketch.py --backbone-checkpoint "$r/best.pt" --device cuda --out "$r/opensketch"
done
python scripts/report_backbones.py --runs "$RUNS" --out output/backbones-10k
echo "=== DONE $(date -u +%FT%TZ)"
