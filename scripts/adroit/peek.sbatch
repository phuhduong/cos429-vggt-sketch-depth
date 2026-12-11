#!/bin/bash
#SBATCH --job-name=peek
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80|a40  # full-memory GPUs only: the 3g.20gb MIG slices run out of memory
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/sketchdata/logs/%x-%j.log
# Intermediate check of a training arm: DifferSketching *selection* split on its latest epoch checkpoint.
# Usage: sbatch --export=ALL,NAME=E1 peek.sbatch. The snapshot lives on node-local /tmp (no scratch quota).
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
SNAP=/tmp/$USER-peek-$SLURM_JOB_ID; mkdir -p $SNAP; trap 'rm -rf $SNAP' EXIT
SRC=$(ls -t runs/sketchdata/$NAME/2*/last.pt | head -1)
STEP=$(.venv/bin/python - "$SRC" "$SNAP/snap.pt" <<'PY'
import sys, torch
s = torch.load(sys.argv[1], map_location='cpu', weights_only=True, mmap=True)
keep = ('model', 'weights_format', 'base', 'epoch', 'step', 'signature', 'run_id')
torch.save({k: s[k] for k in keep if k in s}, sys.argv[2])
print(s['step'])
PY
)
echo "peek $NAME step $STEP from $SRC"
.venv/bin/python -m scripts.benchmark_differsketching --weights $SNAP/snap.pt --out runs/sketchdata/$NAME/peek/step$STEP --device cuda --split selection
