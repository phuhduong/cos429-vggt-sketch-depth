"""Generate RGB-only drawings with the author's pinned style-1 model, resumably."""
import argparse
import importlib.util
import json
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from sketch_depth.manifests import digest, load_version, save_version
from scripts.geometry_suite_arm import write

SOURCE_COMMIT = '2349aee4daf7cb01d8de645b0bbb4f4392fd1395'
PARENTS = ('pilot250-eval-v1', 'shape-adaptation-500-v1')
CACHE = Path('data/generated/informative-style1-v1')


def load_generator(device):
    source = Path('vendor/informative-drawings')
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError('Informative Drawings source revision mismatch')
    provenance = json.loads(Path('data/models/informative-drawings/provenance.json').read_text())
    weights = Path('data/models/informative-drawings/style1.pth')
    if digest(weights.read_bytes()) != provenance['sha256']:
        raise ValueError('Generator checkpoint checksum mismatch')
    spec = importlib.util.spec_from_file_location('informative_drawing_model', source / 'model.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    model = module.Generator(3, 1, 3)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval().requires_grad_(False), provenance


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='mps'); ap.add_argument('--limit', type=int)
    # Defaults reproduce the original MPS cache exactly; Adroit scaling uses a separate CUDA cache.
    ap.add_argument('--parents', nargs='+', default=list(PARENTS)); ap.add_argument('--cache', default=str(CACHE))
    ap.add_argument('--suffix', default='informative-style1')
    args = ap.parse_args(); torch.set_num_threads(1); cv2.setNumThreads(1)
    root = Path('data'); cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    model, provenance = load_generator(args.device)
    jobs = {}; parents = {}
    for name in args.parents:
        rows, info = load_version(root / 'datasets' / name); parents[name] = (rows, info)
        for row in rows:
            if row['split'] == 'excluded': continue
            index = json.loads((root / 'index' / (row['object_id'] + '.json')).read_text())
            for v in row['views'].split(';'):
                v = f'{int(v):05d}'; key = f"{row['object_id']}/{v}"
                jobs[key] = index['views'][v]
    recipe = {'name': 'informative-drawings-style1', 'generator': provenance,
              'source_code_sha256': digest(Path('vendor/informative-drawings/model.py').read_bytes()),
              'input': 'Original 512x512 RGB composited onto white, float32 [0,1]; no crop or flip',
              'output': 'Sigmoid grayscale rounded to uint8, RGB replicated; INTER_AREA resize 512 to 518',
              'geometry_inputs': False, 'generator_frozen': True}
    protocol = {'recipe': recipe, 'size': 518, 'parents': {n: i['version_hash'] for n, (_, i) in parents.items()},
                'source_rgb': {k: r['sha256']['rgb'] for k, r in sorted(jobs.items())}}
    plan = cache / 'protocol.json'
    if plan.exists() and json.loads(plan.read_text()) != protocol: raise ValueError('Generation protocol changed')
    write(plan, protocol); records = {}; started = time.perf_counter()
    for number, (key, rec) in enumerate(sorted(jobs.items())):
        if args.limit is not None and number >= args.limit: break
        path = cache / (key + '.png'); meta = cache / (key + '.json')
        if path.exists() and meta.exists():
            record = json.loads(meta.read_text())
            if record['source_sha256'] != rec['sha256']['rgb'] or digest(path.read_bytes()) != record['sha256']:
                raise ValueError('Cached drawing/source changed')
        else:
            raw = root / rec['rgb']
            if digest(raw.read_bytes()) != rec['sha256']['rgb']: raise ValueError('RGB checksum mismatch')
            with Image.open(raw) as im:
                rgba = im.convert('RGBA')
                rgb = np.array(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB'))
            if rgb.shape != (512, 512, 3): raise ValueError('Expected uncropped 512px source')
            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()[None].to(args.device) / 255
            with torch.inference_mode(): y = model(x)[0, 0].cpu().numpy()
            if y.shape != (512, 512) or not np.isfinite(y).all(): raise ValueError('Invalid generator output')
            gray = np.round(np.clip(y, 0, 1) * 255).astype(np.uint8)
            gray = cv2.resize(gray, (518, 518), interpolation=cv2.INTER_AREA)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.partial.png'); Image.fromarray(gray).save(tmp); tmp.replace(path)
            record = {'path': str(path.relative_to(root)), 'sha256': digest(path.read_bytes()),
                      'source_sha256': rec['sha256']['rgb'], 'generation_device': args.device, 'torch': str(torch.__version__)}
            write(meta, record)
        records[key] = record
        if (number + 1) % 100 == 0: write(cache / 'progress.json', {'images': number + 1, 'total': len(jobs), 'seconds': time.perf_counter() - started})
        if (number + 1) % 500 == 0: print(f'Drawings {number+1}/{len(jobs)}', flush=True)
    if args.limit is not None:
        print('LIMITED generation; dataset versions not frozen', flush=True); return
    manifest = cache / 'manifest.json'
    write(manifest, {'recipe': recipe, 'size': 518, 'records': records})
    cache_spec = {'manifest': str(manifest.relative_to(root)), 'sha256': digest(manifest.read_bytes())}
    for name, (rows, info) in parents.items():
        dest = root / 'datasets' / (name + '-' + args.suffix)
        metadata = {**info.get('metadata', {}), 'drawing_cache': cache_spec, 'sketch_recipe': recipe}
        if dest.exists():
            existing, previous = load_version(dest)
            if existing != rows or previous['metadata'] != metadata: raise ValueError('Existing version differs')
        else:
            save_version(root / 'datasets', dest.name, rows, parent=info['version_hash'], seed=info['seed'],
                         purpose=info['purpose'], metadata=metadata)
    print('COMPLETE generated drawings and frozen dataset versions', flush=True)


if __name__ == '__main__': main()
