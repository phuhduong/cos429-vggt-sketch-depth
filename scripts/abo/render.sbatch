#!/bin/bash
#SBATCH --job-name=abo-render
#SBATCH --partition=class
#SBATCH --account=puother
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/network/%u/vggt-benchmark/runs/sketchdata/logs/%x-%j.log
# Usage: sbatch render.sbatch BATCH   (renders /scratch/network/$USER/abo/glb/BATCH/*.glb)
set -euo pipefail
B=$1; ABO=/scratch/network/$USER/abo; BL=/scratch/network/$USER/tools/blender-4.2.3-linux-x64/blender
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD
rm -f $ABO/glb/$B.part.* $ABO/renders/*.partial.npz   # leftovers of an interrupted attempt
ls $ABO/glb/$B/*.glb > $ABO/glb/$B.list
split -n r/32 -d $ABO/glb/$B.list $ABO/glb/$B.part.
for p in $ABO/glb/$B.part.[0-9][0-9]; do
  $BL -b --factory-startup --python scripts/abo/render_blender.py -- $ABO/renders 20261207 $(cat $p) > $p.log 2>&1 &
done
wait
grep -h -E "^(OK|FAIL)" $ABO/glb/$B.part.*.log | cut -d' ' -f1 | sort | uniq -c
.venv/bin/python -m scripts.abo.to_gobjaverse $ABO/renders --workers 32
# intermediate renders are redundant once converted and indexed (points are kept in data/abo/points)
for f in $ABO/renders/*.npz; do id=$(basename $f .npz); [ -f data/index/abo_$id.json ] && [ -f data/abo/points/$id.npy ] && rm -f $f; done
echo "renders left: $(ls $ABO/renders/*.npz 2>/dev/null | wc -l)"
