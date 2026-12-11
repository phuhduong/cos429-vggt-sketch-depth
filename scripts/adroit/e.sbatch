#!/bin/bash
#SBATCH --job-name=sketchdata
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80|a40  # full-memory GPUs only: the 3g.20gb MIG slices run out of memory
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --output=runs/sketchdata/logs/%x-%j.log
set -euo pipefail
bash scripts/adroit/run_e.sh "$NAME"
