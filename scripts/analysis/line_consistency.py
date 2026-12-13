"""D1 diagnostic: do lines derived from the predicted depth match the input sketch, and does that match track depth error?

For each DifferSketching sketch: predict depth, extract depth-jump and crease lines from it (the same rules as the
design-sketch generator, no mask, so the score is label-free), and score their overlap with the sketch's ink.
Writes one JSON row per sketch with the overlap scores next to the true depth metrics, plus the same overlap for the
ground-truth depth (the ceiling a perfect prediction would reach).

Usage: python -m scripts.analysis.line_consistency --weights W --out DIR [--split selection]
       python -m scripts.analysis.line_consistency --report DIR_A [DIR_B ...]
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

SIZE = 518
TRUNC = 20.


def lines_from_depth(depth, K, mask=None, rim=False):
    """Depth-jump and crease lines. mask limits where lines may appear; rim adds the mask outline (true geometry only)."""
    from sketch_depth.design_sketch import feature_lines
    sil, jump, crease = feature_lines(np.maximum(depth, 1e-6), np.ones(depth.shape, bool), K)
    out = jump | crease
    out[:3] = out[-3:] = False; out[:, :3] = out[:, -3:] = False  # the image border is not a line
    if mask is not None:
        out &= cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if rim:
            out |= mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return out


def ink_hull(ink):
    """Label-free object region: the convex hull of the sketch's ink."""
    out = np.zeros(ink.shape, np.uint8)
    ys, xs = np.nonzero(ink)
    if len(xs) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    return out.astype(bool)


def overlap(lines, ink, radius=3):
    """Label-free agreement between a line map and the ink of a sketch."""
    k = np.ones((2 * radius + 1,) * 2, np.uint8)
    if not lines.any() or not ink.any():
        return dict(precision=0., recall=0., f1=0., chamfer=TRUNC, line_px=int(lines.sum()), ink_px=int(ink.sum()))
    precision = float(cv2.dilate(ink.astype(np.uint8), k).astype(bool)[lines].mean())  # lines that lie on ink
    recall = float(cv2.dilate(lines.astype(np.uint8), k).astype(bool)[ink].mean())    # ink explained by a line
    d_ink = np.minimum(cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3), TRUNC)
    d_line = np.minimum(cv2.distanceTransform((~lines).astype(np.uint8), cv2.DIST_L2, 3), TRUNC)
    chamfer = float(.5 * (d_ink[lines].mean() + d_line[ink].mean()))
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return dict(precision=precision, recall=recall, f1=f1, chamfer=chamfer, line_px=int(lines.sum()), ink_px=int(ink.sum()))


def run(args):
    import torch
    from scripts.benchmark_differsketching import PROTOCOL, reference
    from sketch_depth.evaluate import predict
    from sketch_depth.model import load_model
    from sketch_depth.opensketch import image_input
    from sketch_depth.shape_metrics import measure_shape
    protocol = json.loads(PROTOCOL.read_text())
    out = Path(args.out); (out / 'samples').mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.weights, device); model.eval()
    sketches = [s for s in protocol['sketches'] if args.split in (None, s['split'])][:args.limit]
    for i, s in enumerate(sketches):
        dest = out / 'samples' / f"{s['sketch_id']}.json"
        if dest.exists():
            continue
        view = protocol['views'][s['view_id']]
        ref = reference(view)
        with np.load(view['geometry']) as z:
            gt, gmask = z['depth'], z['mask']
        gt = cv2.resize(gt, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT)
        gmask = cv2.resize(gmask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool) & (gt > 0)
        K = np.asarray(view['K_400'], float).copy(); sc = SIZE / 400
        K[:2] *= sc; K[0, 2] += (sc - 1) / 2; K[1, 2] += (sc - 1) / 2
        x = image_input(s['inputs']['stroke'], SIZE)
        ink = x.mean(0) < .5 if x.shape[0] in (1, 3) else x.mean(-1) < .5
        ink = ink.reshape(SIZE, SIZE)
        pred = predict(model, {'images': torch.from_numpy(x[None])}, device)
        d = np.asarray(pred['depth'][0, ..., 0], np.float32).reshape(SIZE, SIZE)
        row = {'sketch_id': s['sketch_id'], 'model_key': f"{s['category']}/{s['model']}", 'expertise': s['expertise'],
               'split': s['split'], 'pred': overlap(lines_from_depth(d, K), ink),
               'pred_hull': overlap(lines_from_depth(d, K, ink_hull(ink)), ink),
               'pred_in_mask': overlap(lines_from_depth(d, K, gmask), ink),
               'truth': overlap(lines_from_depth(np.where(gmask, gt, gt[gmask].max() * 3), K, gmask, rim=True), ink)}
        try:
            m = measure_shape(d, ref)
            row.update(ordering_accuracy=m['ordering_accuracy'], absrel=m['absrel'], normal_mean_deg=m['normal_mean_deg'])
        except ValueError as e:
            row['error'] = str(e)
        dest.write_text(json.dumps(row))
        if (i + 1) % 200 == 0:
            print(f'{i + 1}/{len(sketches)}', flush=True)
    print('COMPLETE', out, flush=True)


def load(d):
    rows = [json.loads(p.read_text()) for p in sorted(Path(d, 'samples').glob('*.json'))]
    return {r['sketch_id']: r for r in rows if 'error' not in r and r.get('ordering_accuracy') is not None}


def report(dirs):
    from scipy.stats import spearmanr
    metrics = (('ordering_accuracy', 'ordering'), ('absrel', 'AbsRel'), ('normal_mean_deg', 'normals'))
    data = {Path(d).name: load(d) for d in dirs}
    for name, rows in data.items():
        v = list(rows.values())
        print(f'\n== {name}: {len(v)} sketches')
        for src in ('pred', 'pred_hull', 'pred_in_mask', 'truth'):
            print(f'  {src:13s}', '  '.join(f"{k} {np.mean([r[src][k] for r in v]):.3f}" for k in ('precision', 'recall', 'f1', 'chamfer')))
        for src in ('pred', 'pred_hull', 'pred_in_mask'):
            print(f'  Spearman of line score ({src}) with true depth metrics, across sketches:')
            for score in ('precision', 'recall', 'f1', 'chamfer'):
                print(f'    {score:9s}', '  '.join(f"{lab} {spearmanr([r[src][score] for r in v], [r[k] for r in v])[0]:+.2f}" for k, lab in metrics))
    names = list(data)
    for a in names:
        for b in names:
            if a >= b: continue
            ids = sorted(set(data[a]) & set(data[b]))
            print(f'\n== {b} minus {a}, same {len(ids)} sketches: does a gain in line score go with a gain in depth?')
            for src, score in [(x, y) for x in ('pred', 'pred_hull', 'pred_in_mask') for y in ('precision', 'recall', 'f1', 'chamfer')]:
                ds = [data[b][i][src][score] - data[a][i][src][score] for i in ids]
                print(f'    {src:12s} d{score:9s} mean {np.mean(ds):+.3f} |', '  '.join(
                    f"d{lab} rho {spearmanr(ds, [data[b][i][k] - data[a][i][k] for i in ids])[0]:+.2f}" for k, lab in metrics))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='pretrained'); ap.add_argument('--out'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--split', choices=('selection', 'heldout')); ap.add_argument('--limit', type=int)
    ap.add_argument('--report', nargs='+')
    a = ap.parse_args()
    report(a.report) if a.report else run(a)
