#!/bin/bash
# AWS twin of scripts/adroit/peek.sbatch: DifferSketching *selection* split on an arm's latest epoch checkpoint.
# Usage: bash scripts/aws/peek.sh NAME [MIN_STEP]  -- with MIN_STEP, first waits until last.pt has reached it.
# Shares the GPU with the running training job (eval needs well under the free memory).
set -euo pipefail
NAME=$1; MIN_STEP=${2:-0}
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
SNAP=$(mktemp -d /opt/dlami/nvme/peek-XXXX 2>/dev/null || mktemp -d); trap 'rm -rf $SNAP' EXIT
step_of() { .venv/bin/python -c "import sys,torch;print(torch.load(sys.argv[1],map_location='cpu',weights_only=True,mmap=True)['step'])" "$1"; }
while :; do
  SRC=$(ls -t runs/sketchdata/$NAME/2*/last.pt 2>/dev/null | head -1 || true)
  if [ -n "$SRC" ] && [ "$(step_of "$SRC")" -ge "$MIN_STEP" ]; then break; fi
  sleep 300
done
sleep 60  # let an in-progress atomic save settle
STEP=$(.venv/bin/python - "$SRC" "$SNAP/snap.pt" <<'PY'
import sys, torch
s = torch.load(sys.argv[1], map_location='cpu', weights_only=True, mmap=True)
keep = ('model', 'weights_format', 'base', 'epoch', 'step', 'signature', 'run_id')
torch.save({k: s[k] for k in keep if k in s}, sys.argv[2])
print(s['step'])
PY
)
echo "$(date -Is) peek $NAME step $STEP from $SRC"
.venv/bin/python -m scripts.benchmark_differsketching --weights $SNAP/snap.pt --out runs/sketchdata/$NAME/peek/step$STEP --device cuda --split selection
echo "$(date -Is) peek done $NAME step $STEP"
