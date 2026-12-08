#!/usr/bin/env bash
# AI-generated setup script. Run from repository root.
set -euo pipefail
VGGT_PIN=a288dd0f14786c93483e45524328726ab7b1b4ce
if [ ! -d vendor/vggt/.git ]; then
  mkdir -p vendor
  git clone https://github.com/facebookresearch/vggt.git vendor/vggt
fi
git -C vendor/vggt checkout "$VGGT_PIN"
python -m pip install -e '.[test]'
