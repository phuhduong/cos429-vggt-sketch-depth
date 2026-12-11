#!/bin/bash
# AWS copy of scripts/adroit/run_e.sh (only the cd differs). Sketch-data experiment E<n>: train -> verify -> slim -> in-domain eval -> OpenSketch v1/v2 -> DifferSketching.
# Every stage is resumable/cached; resubmitting continues where it stopped.
set -euo pipefail
NAME="$1"
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore::FutureWarning MPLCONFIGDIR=$PWD/tmp/matplotlib PYTHONPATH=$PWD
PY=.venv/bin/python
CFG=configs/sketchdata/$NAME.json
EVAL=configs/sketchdata/eval.json
ARM=runs/sketchdata/$NAME
mkdir -p "$ARM"
[ -f "$ARM/DONE" ] && { echo "already done: $NAME"; exit 0; }
echo "E $NAME on $(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Is)"
if [ "$NAME" = pretrained ]; then
  CKPT=pretrained
else
  $PY -m scripts.informative_train --config "$CFG" --out "$ARM"
  CKPT=$($PY -c "import json;print(json.load(open('$ARM/selected-run.json'))['checkpoint'])")
  [ -f "$ARM/weight-verification.json" ] || $PY -m scripts.verify_suite_weights --config "$CFG" --weights "$CKPT" --out "$ARM/weight-verification.json"
  $PY -m scripts.slim_checkpoint "$CKPT"
fi
echo "in-domain eval start=$(date -Is)"
$PY -m scripts.informative_arm --config "$EVAL" --out "$ARM" --weights "$CKPT"
echo "opensketch start=$(date -Is)"
$PY scripts/benchmark_opensketch.py --weights "$CKPT" --out "$ARM/opensketch-v1" --device cuda --view 1
$PY scripts/benchmark_opensketch.py --weights "$CKPT" --out "$ARM/opensketch-v2" --device cuda --view 2
echo "differsketching start=$(date -Is)"
$PY -m scripts.benchmark_differsketching --weights "$CKPT" --out "$ARM/differsketching" --device cuda --input stroke
$PY - "$ARM" <<'PY'
import json,sys
arm=sys.argv[1]
for p in ('results.json','opensketch-v1/results.json','opensketch-v2/results.json','differsketching/results.json'):
    assert json.load(open(f'{arm}/{p}')).get('complete'),f'incomplete {p}'
PY
rm -rf "$ARM/outputs" "$ARM/opensketch-v1/outputs" "$ARM/opensketch-v2/outputs"
find "$ARM" -name latest.pt -delete
date -Is > "$ARM/DONE"
echo "DONE $NAME $(date -Is)"
