#!/bin/bash
#SBATCH --job-name=ds-freeze
#SBATCH --partition=class
#SBATCH --account=puother
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/sketchdata/logs/%x-%j.log
# Usage: sbatch design_sketch_freeze.sbatch PARENT CACHE
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD
.venv/bin/python -m scripts.prepare_design_sketches --parents $1 --cache $2 --workers 32
