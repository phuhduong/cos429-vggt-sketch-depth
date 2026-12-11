#!/bin/bash
#SBATCH --job-name=design-sketch
#SBATCH --partition=class
#SBATCH --account=puother
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/sketchdata/logs/%x-%A_%a.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD
.venv/bin/python -m scripts.prepare_design_sketches --parents shape-adaptation-10k-v1 --workers 32 --shard $SLURM_ARRAY_TASK_ID --shards 4
