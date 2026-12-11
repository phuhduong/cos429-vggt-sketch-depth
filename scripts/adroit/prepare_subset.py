"""Freeze a small, object-disjoint timing subset and list its required assets."""
import json
import random
from pathlib import Path
from sketch_depth.manifests import load_version, save_version

parent = Path('data/datasets/shape-adaptation-500-v1-informative-style1')
rows, info = load_version(parent)
rng = random.Random(20261210)
selected = []
for split, count in [('train', 12), ('validation', 6)]:
    selected.extend(rng.sample([r for r in rows if r['split'] == split], count))
dest = Path('data/datasets/adroit-timing-18-v1')
if not dest.exists():
    save_version(dest.parent, dest.name, selected, parent=info['version_hash'], seed=info['seed'],
                 metadata={**info['metadata'], 'purpose_note': 'Timing only; 12 train and 6 validation objects, no scientific accuracy claims.'})
else:
    frozen, _ = load_version(dest)
    assert sorted(r['object_id'] for r in frozen) == sorted(r['object_id'] for r in selected)
files = {str(dest/'objects.csv'), str(dest/'version.json')}
spec = info['metadata']['drawing_cache']
files.add('data/' + spec['manifest'])
cache = json.loads(Path('data', spec['manifest']).read_text())
for row in selected:
    index_path = Path('data/index') / (row['object_id'] + '.json')
    files.add(str(index_path))
    index = json.loads(index_path.read_text())
    for view in row['views'].split(';'):
        view = f'{int(view):05d}'
        rec = index['views'][view]
        for key in rec['sha256']:
            files.add('data/' + rec[key])
        files.add('data/' + cache['records'][row['object_id']+'/'+view]['path'])
Path('runs/adroit-benchmark').mkdir(parents=True, exist_ok=True)
Path('runs/adroit-benchmark/transfer-files.txt').write_text('\n'.join(sorted(files))+'\n')
print(json.dumps({'files':len(files), 'bytes':sum(Path(p).stat().st_size for p in files), 'dataset':str(dest)}))
