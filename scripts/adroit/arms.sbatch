#!/bin/bash
# Array over one arm list: sbatch --array=0-N%4 --export=LIST=now scripts/adroit/arms.sbatch
#SBATCH --job-name=vggt-arms
#SBATCH --partition=gpu
#SBATCH --account=puother
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/adroit/logs/%x-%A_%a.log
set -euo pipefail
cd /scratch/network/$USER/vggt-benchmark
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" configs/adroit/arms-$LIST.txt)
exec scripts/adroit/run_arm.sh "$NAME"
