#!/bin/bash
# Index + reference-geometry QC for the 20k training expansion, then freeze the
# dataset version. Run only after `prepare_adaptation20k fetch` finishes on a
# login node: compute nodes have no internet access. Safe to resubmit; finished
# objects are cached under data/adaptation20k-preparation/objects.
#SBATCH --job-name=prep20k
#SBATCH --partition=class
#SBATCH --account=puother
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/data20k/prepare-%j.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
.venv/bin/python -m scripts.prepare_adaptation20k prepare --workers "$SLURM_CPUS_PER_TASK"
