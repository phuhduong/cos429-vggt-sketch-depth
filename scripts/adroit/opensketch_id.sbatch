#!/bin/bash
#SBATCH --job-name=os-id
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=runs/adroit/logs/%x-%j.log
# OpenSketch drawings translated by Informative Drawings, scored with the frozen landmark protocol.
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
ckpt() { $PY -c "import json;print(json.load(open('runs/adroit/$1/selected-run.json'))['checkpoint'])"; }
ROOT=data/generated/opensketch-informative-style1
for a in baseline depth depth-backbone-full depth-n10000-e5 point point-n10000-e5 depth-mixed-style; do
  W=pretrained; [ $a = baseline ] || W=$(ckpt $a)
  # same model on the original drawings, same GPU, for an apples-to-apples paired delta
  [ -f output/opensketch-orig/$a.json ] || $PY -m scripts.opensketch_depthmaps --weights "$W" --out output/opensketch-orig/$a.npz
  $PY -m scripts.opensketch_depthmaps --weights "$W" --image-root $ROOT --out output/opensketch-viz-id/$a.npz
done
echo ID DONE
