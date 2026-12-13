#!/bin/bash
# Fixed-FOV control + FOV-varied (dolly zoom) re-render of one parent dataset, end to end, on the AWS box.
# Usage: nohup bash scripts/render/run_aws.sh c2s|gobj|abo [JOBS] > runs/render-<pair>.log 2>&1 &
#   c2s:  CAD2Sketch final meshes (data/external/cad2sketch/raw/<id>/shape_N.obj), parent cad2sketch-v1
#   gobj: Objaverse .glb of the G-Objaverse 10k objects (downloaded to data/external/objaverse), parent
#         shape-adaptation-10k-v1
#   abo:  Amazon Berkeley Objects .glb of the abo-v1 objects (paths in data/external/abo/paths.txt, one
#         '<dir>/<id>.glb' per line; downloaded from ABO's public bucket to data/external/abo/glb), parent abo-v1.
#         abo-v1 already excludes DifferSketching's ABO models, and excluded rows are never rendered.
# Steps (each resumable): mesh list -> JOBS parallel Blender processes (render_views.py writes
# fixed/ and fov/ per mesh) -> convert both sets -> paired versions (<pair>fix-v1, <pair>fov-v1, same
# objects) -> design-sketch drawing caches and versions (<pair>fix-v1-design-sketch, ...).
# JOBS defaults to 5 so the GPU training job keeps CPU headroom on the 8-vCPU instance.
set -euo pipefail
PAIR=$1; JOBS=${2:-5}
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=$PWD PYTHONWARNINGS=ignore
PY=.venv/bin/python
BLENDER=${BLENDER:-$HOME/tools/blender-4.2.3-linux-x64/blender}
case $PAIR in
  c2s)  PARENT=data/datasets/cad2sketch-v1 ;;
  gobj) PARENT=data/datasets/shape-adaptation-10k-v1 ;;
  abo)  PARENT=data/datasets/abo-v1 ;;
  *) echo "unknown pair $PAIR"; exit 2 ;;
esac
OUT=$HOME/renders/$PAIR; mkdir -p "$OUT"
echo "$(date -Is) $PAIR: mesh list"
$PY - "$PAIR" "$PARENT" "$OUT/meshes.txt" <<'PY'
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
pair, parent, dest = sys.argv[1:]
rows = [r for r in csv.DictReader(open(f'{parent}/objects.csv')) if r['split'] != 'excluded']
if pair == 'c2s':
    from sketch_depth.cad2sketch import last_mesh
    paths = []
    for r in rows:
        try:
            paths.append(str(last_mesh(Path('data/external/cad2sketch/raw') / r['source_id'].split('/', 1)[1]).resolve()))
        except ValueError:
            pass
elif pair == 'abo':
    import subprocess
    where = {Path(l).stem: l.strip() for l in open('data/external/abo/paths.txt') if l.strip()}
    glb = Path('data/external/abo/glb'); glb.mkdir(parents=True, exist_ok=True)
    def fetch(r):
        oid = r['source_id'].split('/', 1)[1]
        f = glb / f'{oid}.glb'
        if not f.exists() and oid in where:
            part = f.with_suffix('.part')
            ok = subprocess.run(['curl', '-sSfL', '--retry', '3', '-o', str(part),
                                 'https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/' + where[oid]]).returncode == 0
            if ok: part.rename(f)
        if f.exists():
            return str(f.resolve())
        print('download failed', r['object_id'], flush=True)
    with ThreadPoolExecutor(8) as pool:
        paths = [p for p in pool.map(fetch, rows) if p]
else:
    from huggingface_hub import hf_hub_download
    mapping = json.load(open('data/catalog/mapping.json'))
    def fetch(r):
        try:
            return str(Path(hf_hub_download('allenai/objaverse', 'glbs/' + mapping[r['source_id']], repo_type='dataset',
                                            local_dir='data/external/objaverse')).resolve())
        except Exception as e:
            print('download failed', r['object_id'], repr(e), flush=True)
    with ThreadPoolExecutor(16) as pool:
        paths = [p for p in pool.map(fetch, rows) if p]
Path(dest).write_text('\n'.join(paths) + '\n')
print(pair, 'meshes', len(paths), 'of', len(rows), flush=True)
PY
echo "$(date -Is) $PAIR: render with $JOBS Blender processes"
rm -f "$OUT"/part.* "$OUT"/fixed/*.partial.npz "$OUT"/fov/*.partial.npz
split -n l/$JOBS -d -a 2 "$OUT/meshes.txt" "$OUT/part."
for part in "$OUT"/part.[0-9][0-9]; do
  xargs -a "$part" "$BLENDER" -b --factory-startup --python scripts/render/render_views.py -- "$OUT" 20261207 \
    > "$part.log" 2>&1 &
done
wait
echo "$(date -Is) $PAIR: rendered fixed=$(ls "$OUT"/fixed/*.npz | wc -l) fov=$(ls "$OUT"/fov/*.npz | wc -l) failed=$(ls "$OUT"/*.failed 2>/dev/null | wc -l)"
for sub in fixed fov; do
  SET=${PAIR}$([ $sub = fixed ] && echo fix || echo fov)
  $PY -m scripts.render.to_gobjaverse "$OUT/$sub" --set "$SET" --workers "$JOBS"
done
for SET in ${PAIR}fix ${PAIR}fov; do
  OTHER=$([ $SET = ${PAIR}fix ] && echo ${PAIR}fov || echo ${PAIR}fix)
  [ -d data/datasets/$SET-v1 ] || $PY -m scripts.render.make_version --set $SET --parent $PARENT --match $OTHER
  [ -d data/datasets/$SET-v1-design-sketch ] || \
    $PY -m scripts.prepare_design_sketches --parents $SET-v1 --cache data/generated/design-sketch-$SET-v1 --workers "$JOBS"
done
echo "$(date -Is) $PAIR: DONE"
