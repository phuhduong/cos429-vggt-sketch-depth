"""DifferSketching benchmark: 1-view depth from human sketches vs depth ray-cast at the fitted camera.

Metrics reuse sketch_depth.shape_metrics (same definitions as the in-domain evaluation): depth-order
accuracy on reference-only pixel pairs, median-scaled AbsRel, normal error (reference intrinsics).
Scored inside the reference object mask only. Aggregation: mean over sketches of a 3D model, then
mean over models ("model macro"); also per category, per expertise and per split (selection/heldout).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np

PROTOCOL = Path('data/differsketching/protocol.json')
SIZE = 518
METRICS = ('ordering_accuracy', 'absrel', 'normal_mean_deg')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    tmp.replace(path)


def reference(view, cache={}):
    from sketch_depth.shape_metrics import prepare_reference
    if view['view_id'] not in cache:
        with np.load(view['geometry']) as z:
            depth, mask = z['depth'], z['mask']
        depth = cv2.resize(depth, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT)
        mask = cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool) & (depth > 0)
        K = np.asarray(view['K_400'], float).copy()
        s = SIZE / 400
        K[:2] *= s
        K[0, 2] += (s - 1) / 2
        K[1, 2] += (s - 1) / 2
        cache[view['view_id']] = prepare_reference(depth, mask, K, view['view_id'])
    return cache[view['view_id']]


def aggregate(records):
    def macro(rows, key):
        by = {}
        for r in rows:
            by.setdefault(r['model_key'], []).append(r[key])
        vals = [np.mean(v) for v in by.values() if all(x is not None for x in v)]
        return {'value': float(np.mean(vals)) if vals else None, 'models': len(vals), 'sketches': len(rows)}
    out = {}
    for head in ('depth', 'point'):
        rows = [r for r in records if r['head'] == head]
        groups = {'all': rows}
        for field in ('split', 'category', 'expertise'):
            for value in sorted({r[field] for r in rows}):
                groups[f'{field}={value}'] = [r for r in rows if r[field] == value]
        out[head] = {g: {m: macro(rs, m) for m in METRICS} for g, rs in groups.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='pretrained')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--input', default='stroke', choices=('stroke', 'global', 'original'))
    ap.add_argument('--limit', type=int)
    ap.add_argument('--split', choices=('selection', 'heldout'),
                    help='score one split only (intermediate checks use selection, keeping held-out untouched)')
    args = ap.parse_args()
    import torch
    from sketch_depth.evaluate import predict
    from sketch_depth.model import VGGT_COMMIT, load_model
    from sketch_depth.opensketch import image_input
    from sketch_depth.shape_metrics import measure_shape
    protocol = json.loads(PROTOCOL.read_text())
    out = Path(args.out)
    signature = {'weights': args.weights, 'upstream_commit': VGGT_COMMIT, 'device': args.device, 'input': args.input,
                 'size': SIZE, 'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                 'scoring_code_sha256': hashlib.sha256(Path('sketch_depth/shape_metrics.py').read_bytes()).hexdigest()}
    if args.split:  # absent for full runs, so their signatures are unchanged
        signature['split'] = args.split
    if (out / 'run.json').exists() and json.loads((out / 'run.json').read_text())['signature'] != signature:
        raise ValueError('Changed run signature')
    write(out / 'run.json', {'signature': signature, 'status': 'running'})
    device = torch.device(args.device)
    model = load_model(args.weights, device)
    model.eval()
    pool = [s for s in protocol['sketches'] if args.split in (None, s['split'])]
    sketches = pool[:args.limit]
    records, started = [], time.perf_counter()
    for i, s in enumerate(sketches):
        dest = out / 'samples' / f"{s['sketch_id']}.json"
        if dest.exists():
            records += json.loads(dest.read_text())
            continue
        path = s['inputs'][args.input]
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != s['sha256'][args.input]:
            raise ValueError(f'Changed asset {path}')
        view = protocol['views'][s['view_id']]
        ref = reference(view)
        img = torch.from_numpy(image_input(path, SIZE)[None])
        pred = predict(model, {'images': img}, device)
        rows = []
        for head, d in (('depth', pred['depth'][0, ..., 0]), ('point', pred['world_points'][0, ..., 2])):
            base = {'sketch_id': s['sketch_id'], 'view_id': s['view_id'], 'model_key': f"{s['category']}/{s['model']}",
                    'category': s['category'], 'expertise': s['expertise'], 'split': s['split'], 'head': head,
                    'input': args.input}
            try:
                m = measure_shape(d, ref)
                rows.append({**base, **{k: m[k] for k in METRICS}, 'ordering_pairs': m['ordering_pairs']})
            except ValueError as e:  # invalid prediction counts as worst case, not an exclusion
                rows.append({**base, 'ordering_accuracy': 0., 'absrel': 1., 'normal_mean_deg': 180., 'error': str(e)})
        write(dest, rows)
        records += rows
        if (i + 1) % 200 == 0:
            write(out / 'results.json', {'complete': False, 'groups': aggregate(records)})
            print(f'{i + 1}/{len(sketches)} sketches, {(time.perf_counter() - started) / (i + 1):.2f}s each', flush=True)
    complete = args.limit is None and len(records) == 2 * len(pool)
    write(out / 'results.json', {'complete': complete, 'groups': aggregate(records)})
    write(out / 'run.json', {'signature': signature, 'status': 'complete' if complete else 'partial'})
    print('COMPLETE' if complete else 'PARTIAL', out, flush=True)


if __name__ == '__main__':
    main()
