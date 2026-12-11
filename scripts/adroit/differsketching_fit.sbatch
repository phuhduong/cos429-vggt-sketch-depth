#!/bin/bash
#SBATCH --job-name=ds-fit
#SBATCH --partition=class
#SBATCH --account=puother
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/sketchdata/logs/%x-%A_%a.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD
.venv/bin/python -m scripts.prepare_differsketching --workers 32 --shard $SLURM_ARRAY_TASK_ID --shards 6
