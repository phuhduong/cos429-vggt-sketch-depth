#!/bin/bash
#SBATCH --job-name=vggt-bench
#SBATCH --partition=gpu
#SBATCH --account=puother
#SBATCH --qos=gpu-short
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/slurm-%j.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 OPENCV_IO_ENABLE_OPENEXR=1
nvidia-smi
.venv/bin/python -m scripts.adroit.benchmark --precision bf16 --steps 100 --out runs/a100-bf16.json
.venv/bin/python -m scripts.adroit.benchmark --precision fp32 --steps 25 --out runs/a100-fp32.json
