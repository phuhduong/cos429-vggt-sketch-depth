#!/bin/bash
# Train an arm, then evaluate on DifferSketching only (all sketches; selection and held-out splits are separated in
# the results). Same stages as scripts/aws/run_e.sh minus in-domain and OpenSketch. Resumable; works on any machine.
set -euo pipefail
NAME="$1"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore::FutureWarning MPLCONFIGDIR=$PWD/tmp/matplotlib PYTHONPATH=$PWD
PY=.venv/bin/python
CFG=configs/sketchdata/$NAME.json
ARM=runs/sketchdata/$NAME
mkdir -p "$ARM"
[ -f "$ARM/DONE" ] && { echo "already done: $NAME"; exit 0; }
echo "DS-arm $NAME on $(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Is)"
$PY -m scripts.informative_train --config "$CFG" --out "$ARM"
CKPT=$($PY -c "import json;print(json.load(open('$ARM/selected-run.json'))['checkpoint'])")
[ -f "$ARM/weight-verification.json" ] || $PY -m scripts.verify_suite_weights --config "$CFG" --weights "$CKPT" --out "$ARM/weight-verification.json"
$PY -m scripts.slim_checkpoint "$CKPT"
echo "differsketching start=$(date -Is)"
$PY -m scripts.benchmark_differsketching --weights "$CKPT" --out "$ARM/differsketching" --device cuda --input stroke
$PY -c "import json,sys; assert json.load(open('$ARM/differsketching/results.json')).get('complete'), 'incomplete'"
find "$ARM" -name latest.pt -delete
date -Is > "$ARM/DONE"
echo "DONE $NAME $(date -Is)"
