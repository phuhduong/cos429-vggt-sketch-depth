#!/bin/bash
# Full evaluation of one saved checkpoint (e.g. a mid-run snapshot), the same stages a finished arm runs:
# in-domain, OpenSketch view 1 and 2, DifferSketching (all splits). Resumable.
#   sbatch --export=ALL,NAME=E3-step20000,CKPT=runs/sketchdata/eval/E3-step20000/step020000.pt scripts/adroit/eval_checkpoint.sbatch
#SBATCH --job-name=eval-ckpt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80|a40
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/sketchdata/logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore::FutureWarning MPLCONFIGDIR=$PWD/tmp/matplotlib PYTHONPATH=$PWD
PY=.venv/bin/python
OUT=runs/sketchdata/eval/$NAME
mkdir -p "$OUT"
echo "eval $NAME $CKPT on $(hostname) start=$(date -Is)"
$PY -m scripts.informative_arm --config configs/sketchdata/eval.json --out "$OUT" --weights "$CKPT"
$PY scripts/benchmark_opensketch.py --weights "$CKPT" --out "$OUT/opensketch-v1" --device cuda --view 1
$PY scripts/benchmark_opensketch.py --weights "$CKPT" --out "$OUT/opensketch-v2" --device cuda --view 2
$PY -m scripts.benchmark_differsketching --weights "$CKPT" --out "$OUT/differsketching" --device cuda --input stroke
rm -rf "$OUT/outputs" "$OUT/opensketch-v1/outputs" "$OUT/opensketch-v2/outputs"
date -Is > "$OUT/DONE"
echo "DONE $NAME $(date -Is)"
