#!/bin/bash
# Train -> verify frozen weights -> 210-object evaluation -> OpenSketch for one arm.
# Every stage is resumable/cached, so resubmitting a failed or timed-out arm continues it.
set -euo pipefail
NAME="$1"
cd /scratch/network/$USER/vggt-benchmark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore::FutureWarning MPLCONFIGDIR=$PWD/tmp/matplotlib PYTHONPATH=$PWD
PY=.venv/bin/python
CFG=configs/adroit/$NAME.json
ARM=runs/adroit/$NAME
mkdir -p "$ARM"
[ -f "$ARM/DONE" ] && { echo "already done: $NAME"; exit 0; }
echo "ARM $NAME on $(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Is)"
if [ "$NAME" = baseline ]; then
  CKPT=pretrained
else
  $PY -m scripts.informative_train --config "$CFG" --out "$ARM"
  CKPT=$($PY -c "import json;print(json.load(open('$ARM/selected-run.json'))['checkpoint'])")
  $PY -m scripts.verify_suite_weights --config "$CFG" --weights "$CKPT" --out "$ARM/weight-verification.json"
fi
echo "evaluate start=$(date -Is)"
$PY -m scripts.informative_arm --config "$CFG" --out "$ARM" --weights "$CKPT"
echo "human start=$(date -Is)"
$PY scripts/benchmark_opensketch.py --weights "$CKPT" --out "$ARM/human" --device cuda
$PY - "$ARM" <<'PY'
import json,sys
arm=sys.argv[1]
for p in (f'{arm}/results.json',f'{arm}/human/results.json'):
    assert json.load(open(p)).get('complete'),f'incomplete {p}'
PY
# Space: per-object prediction arrays (~2.5 GB/arm) are only needed to build results/overlays,
# which are now written. Resume-only checkpoints duplicate last.pt.
rm -rf "$ARM/outputs" "$ARM/human/outputs"
find "$ARM" -name latest.pt -delete
date -Is > "$ARM/DONE"
echo "DONE $NAME $(date -Is)"
