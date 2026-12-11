#!/bin/bash
#SBATCH --job-name=os-viz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=runs/adroit/logs/%x-%j.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
ckpt() { $PY -c "import json;print(json.load(open('runs/adroit/$1/selected-run.json'))['checkpoint'])"; }
$PY -m scripts.opensketch_depthmaps --weights pretrained --out output/opensketch-viz/baseline.npz
for a in depth-backbone-full depth-n10000-e5 point-n10000-e5 depth-mixed-style; do
  $PY -m scripts.opensketch_depthmaps --weights "$(ckpt $a)" --out output/opensketch-viz/$a.npz
done
echo VIZ DONE
