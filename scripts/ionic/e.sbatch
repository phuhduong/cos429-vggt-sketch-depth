#!/bin/bash
# Ionic (CS cluster) sketch-data arm: same stages as scripts/aws/run_e.sh (train -> verify -> slim -> evals).
# Submit from /n/fs/scratch/$USER/vggt-benchmark:
#   sbatch --export=ALL,NAME=A1 --job-name=A1 scripts/ionic/e.sbatch
# Partition cs is not preemptible (7-day limit). Resubmitting resumes from last.pt.
#SBATCH --account=allcs
#SBATCH --partition=cs
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=runs/sketchdata/logs/%x-%j.log
set -euo pipefail
cd /n/fs/scratch/$USER/vggt-benchmark
export XDG_CACHE_HOME=/n/fs/scratch/$USER/.cache
bash scripts/aws/run_e.sh "$NAME"
