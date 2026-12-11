#!/bin/bash
# After the 10k version is frozen: nested 5k subset, then one CUDA drawing cache for 500/1k/5k/10k.
#SBATCH --job-name=drawings
#SBATCH --partition=gpu
#SBATCH --account=puother
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/data20k/drawings-%j.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
.venv/bin/python -m scripts.make_scaling_versions
.venv/bin/python -m scripts.prepare_informative_drawings --device cuda \
  --cache data/generated/informative-style1-cuda-v1 --suffix informative-cuda \
  --parents shape-adaptation-500-v1 shape-adaptation-1000-v1 shape-adaptation-5k-v1 shape-adaptation-10k-v1
.venv/bin/python -m scripts.adroit.compare_drawings
