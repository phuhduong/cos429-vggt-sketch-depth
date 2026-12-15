"""Poster figures built from training data (no model inference). Run where the datasets are:

    PYTHONPATH=$PWD OPENCV_IO_ENABLE_OPENEXR=1 python -m scripts.poster.make_figures --out docs/poster/assets \
        [--fov-npz tmp/fov-strip.npz] [--only sources augment explain views fov chart]

Writes new-*.png (300 dpi): training sources, every augmentation, what depth / points / normals are, the training
views of one object, one object at several fields of view, and ordering against views per object.
Depth colours match the rest of the poster: yellow = near, purple = far.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

GOBJ = 'data/datasets/shape-adaptation-10k-v1-design-sketch'
GOBJ20 = 'data20/datasets/shape-adaptation-10k-v2-20view-design-sketch'  # its own root, as in configs/sketchdata/V20.json
ABO = 'data/datasets/abo-v1-design-sketch'
C2S = 'data/datasets/cad2sketch-v1'
INFORMATIVE = 'data/datasets/shape-adaptation-10k-v1-informative-cuda'
HOMOGRAPHY = {'p': 1., 'max_deg': 10, 'roll_deg': 10, 'zoom': [.85, 1.15], 'shift': .05}
OBJECT = '00116695e48c49de967cccd4b9b7455a'  # the G-Objaverse object already on the poster (Fig. 2)
INK = '#222222'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': .03})


def open_ds(version, split='train', augment=None, root='data'):
    from sketch_depth.data import open_dataset
    kw = {'augment': augment} if augment else {}
    return open_dataset(root, version, split, training=True, verify=False, **kw)


def find(ds, key):
    return next(i for i, r in enumerate(ds.rows) if key in r['object_id'])


def sample(ds, i, view=None, epoch=0):
    if view is not None:
        ds.rows[i] = {**ds.rows[i], 'views': view}
    ds.epoch = epoch
    return ds[i]


def image(s):
    return (s['images'][0].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)


def depth_rgb(depth, mask):
    out = np.full(depth.shape + (3,), 255, np.uint8)
    if mask.any():
        lo, hi = np.percentile(depth[mask], [1, 99])
        t = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        out[mask] = (plt.cm.viridis(1 - t)[..., :3] * 255).astype(np.uint8)[mask]
    return out


def depth_of(s):
    return depth_rgb(s['depths'][0].numpy(), s['point_masks'][0].numpy().astype(bool))


def lift(depth, K):
    y, x = np.indices(depth.shape)
    return np.stack([(x - K[0, 2]) / K[0, 0] * depth, (y - K[1, 2]) / K[1, 1] * depth, depth], -1)


def normals_rgb(depth, mask, K, step=2):
    p = lift(depth, K)
    dx = p[:-step, step:] - p[:-step, :-step]
    dy = p[step:, :-step] - p[:-step, :-step]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-9)
    n[n[..., 2] > 0] *= -1  # face the camera
    ok = mask[:-step, :-step] & mask[:-step, step:] & mask[step:, :-step]
    d = depth[:-step, :-step].clip(1e-6)
    ok &= (np.abs(depth[:-step, step:] - d) < .03 * d) & (np.abs(depth[step:, :-step] - d) < .03 * d)
    out = np.full(depth.shape + (3,), 255, np.uint8)
    out[:-step, :-step][ok] = ((n * [1, -1, -1] + 1) / 2 * 255).astype(np.uint8)[ok]
    return out


def strip(tiles, labels, path, width=2.0, title=None, rows=1):
    cols = -(-len(tiles) // rows)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, (width + .32) * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, t, l in zip(axes.ravel(), tiles, labels):
        ax.imshow(t); ax.set_title(l, fontsize=9, y=-.14, color=INK)
    if title:
        fig.suptitle(title, x=.01, ha='left', fontsize=10)
    fig.subplots_adjust(wspace=.04, hspace=.2)
    fig.savefig(path); plt.close(fig); print('wrote', path, flush=True)


def fig_sources(out, picks):
    tiles, labels = [], []
    for name, version, key in (('G-Objaverse', GOBJ, picks[0]), ('ABO', ABO, picks[1]), ('CAD2Sketch', C2S, picks[2])):
        ds = open_ds(version)
        i = find(ds, key) if isinstance(key, str) else key
        s = sample(ds, i, view=ds.rows[i]['views'].split(';')[0]) if version != C2S else sample(ds, i)
        tiles += [image(s), depth_of(s)]; labels += [name, 'its depth label']
        print(name, i, ds.rows[i]['object_id'], flush=True)
    strip(tiles, labels, out / 'new-sources.png')
    strip(tiles[0::2] + tiles[1::2], labels[0::2] + ['depth label'] * 3, out / 'new-sources-grid.png', rows=2)


def fig_augment(out):
    cols = [('Original', None), ('Re-drawn', {'redraw': True}), ('Stroke perturbation', {'strokes': {'p': 1.}}),
            ('Homography', {'homography': HOMOGRAPHY}), ('Style mix', {'style_mix': {'p': 1., 'version': INFORMATIVE}}),
            ('Hatching', {'hatching': {'p': 1.}}), ('Gaps and stray strokes', {'novice': {'p': 1.}}),
            ('Dark ink, no guides', {'redraw': True, 'ink': {'p': 1.}, 'construction': {'keep': 0.}})]
    tiles, deps = [], []
    for name, aug in cols:
        ds = open_ds(GOBJ, augment=aug)
        s = sample(ds, find(ds, OBJECT), view='00000', epoch=(3 if 'strokes' in aug else 1) if aug else 0)
        tiles.append(image(s)); deps.append(depth_of(s))
    strip(tiles, [c[0] for c in cols], out / 'new-augmentations.png', rows=2)
    strip(tiles + deps, [c[0] for c in cols] + ['depth label'] * len(cols), out / 'new-augmentations-with-depth.png', width=1.7, rows=2)


def fig_explain(out):
    ds = open_ds(GOBJ)
    s = sample(ds, find(ds, OBJECT), view='00000')
    depth, mask, K = s['depths'][0].numpy(), s['point_masks'][0].numpy().astype(bool), s['intrinsics'][0].numpy()
    fig = plt.figure(figsize=(10.4, 2.9))
    for k, (img, lab) in enumerate(((image(s), 'Input sketch'), (depth_rgb(depth, mask), 'Depth map: distance along\nthe camera axis, per pixel'))):
        ax = fig.add_subplot(1, 4, k + 1); ax.imshow(img); ax.axis('off'); ax.set_title(lab, fontsize=9, y=-.22, color=INK)
    ax = fig.add_subplot(1, 4, 3, projection='3d')
    import cv2
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    p = lift(depth, K)[inner][::3]
    lo, hi = np.percentile(p[:, 2], [1, 99])
    ax.scatter(p[:, 0], p[:, 2], -p[:, 1], c=plt.cm.viridis(1 - np.clip((p[:, 2] - lo) / (hi - lo), 0, 1)), s=1.6, linewidths=0)
    ax.view_init(elev=28, azim=-50); ax.set_box_aspect(np.ptp(p[:, [0, 2, 1]], axis=0), zoom=1.3); ax.set_axis_off()
    ax.set_title('Point map: an (x, y, z) position\nper pixel, seen from the side', fontsize=9, y=-.22, color=INK)
    ax = fig.add_subplot(1, 4, 4); ax.imshow(normals_rgb(depth, mask, K)); ax.axis('off')
    ax.set_title('Surface normals: the direction\neach patch of surface faces', fontsize=9, y=-.22, color=INK)
    fig.subplots_adjust(wspace=.05)
    fig.savefig(out / 'new-depth-points-normals.png'); plt.close(fig); print('wrote new-depth-points-normals.png', flush=True)


def fig_rgb(out):
    ds = open_ds(GOBJ)
    s = sample(ds, find(ds, OBJECT), view='00000')
    rgb = np.asarray(s['rgb'][0])
    rgb = (rgb * 255).round().astype(np.uint8) if rgb.max() <= 1.001 else rgb.astype(np.uint8)
    strip([rgb, image(s), depth_of(s)], ['Colour render', 'Line drawing of the same view', 'Depth'], out / 'new-rgb-sketch-depth.png')


def azimuth(s):
    c = s['c2w'][0].numpy()[:3, 3]
    return float(np.arctan2(c[1], c[0]))


def fig_views(out):
    near, spread = open_ds(GOBJ), open_ds(GOBJ20, root='data20')
    i, j = find(near, OBJECT), find(spread, OBJECT)
    nv, sv = near.rows[i]['views'].split(';'), spread.rows[j]['views'].split(';')
    ns = [sample(near, i, view=v) for v in sorted(nv)]
    ss = [sample(spread, j, view=v) for v in sv]
    ss.sort(key=azimuth)
    pick = [ss[round(k * (len(ss) - 1) / 5)] for k in range(6)]
    fig = plt.figure(figsize=(11.2, 3.9))
    gs = fig.add_gridspec(2, 7, width_ratios=[1.15] + [1] * 6, hspace=.28, wspace=.05)
    for r, (group, shown, name) in enumerate(((ns, ns, f'Baseline: {len(ns)} neighbouring views'), (ss, pick, f'Spread views ({len(ss)} shown as dots, 6 drawn)'))):
        ax = fig.add_subplot(gs[r, 0], projection='polar')
        ax.scatter([azimuth(s) for s in group], [1] * len(group), s=26, color='#D55E00', zorder=3)
        ax.scatter([0], [0], s=60, color=INK, marker='s'); ax.set_ylim(0, 1.25); ax.set_xticks([]); ax.set_yticks([])
        ax.spines['polar'].set_color('#bbbbbb'); ax.set_xlabel('cameras from above', fontsize=7.5, color=INK, labelpad=2)
        for c, s in enumerate(shown):
            a = fig.add_subplot(gs[r, 1 + c]); a.imshow(image(s)); a.axis('off')
            if c == 0:
                a.set_title(name, fontsize=10, color=INK, loc='left', pad=4)
    fig.savefig(out / 'new-training-views.png'); plt.close(fig); print('wrote new-training-views.png', flush=True)

    # Schematic: several views of one object enter VGGT together; each gets its own depth map.
    three = [pick[0], pick[2], pick[4]]
    fig, ax = plt.subplots(figsize=(10.4, 3.1)); ax.set_xlim(0, 10.4); ax.set_ylim(0, 3.1); ax.axis('off')
    for k, s in enumerate(three):
        y = 2.08 - k * 1.02
        ax.imshow(image(s), extent=(.1, 1.06, y, y + .96), zorder=2)
        ax.imshow(depth_of(s), extent=(8.2, 9.16, y, y + .96), zorder=2)
        ax.annotate('', xy=(2.62, 1.55 + (1 - k) * .3), xytext=(1.12, y + .48), arrowprops=dict(arrowstyle='->', color=INK, lw=1))
        ax.annotate('', xy=(8.14, y + .48), xytext=(7.42, 1.55 + (1 - k) * .3), arrowprops=dict(arrowstyle='->', color=INK, lw=1))
    box = dict(boxstyle='round,pad=.5', fc='#f3ece2', ec='#E77500', lw=1.5)
    ax.text(3.95, 1.55, 'Aggregator\nattention within each\nsketch and across sketches', ha='center', va='center', fontsize=9, bbox=box, color=INK)
    ax.text(6.7, 1.55, 'Depth head\nPoint head', ha='center', va='center', fontsize=9.5, bbox=box, color=INK)
    ax.annotate('', xy=(5.98, 1.55), xytext=(5.42, 1.55), arrowprops=dict(arrowstyle='->', color=INK, lw=1))
    ax.text(.58, 3.07, 'Sketches of one object', ha='center', va='bottom', fontsize=9, color=INK)
    ax.text(8.68, 3.07, 'One depth map per sketch', ha='center', va='bottom', fontsize=9, color=INK)
    ax.text(9.3, 1.55, 'reference\ndepth shown', ha='left', va='center', fontsize=7.5, color='#666666')
    ax.set_aspect('equal')
    fig.savefig(out / 'new-multiview-input.png'); plt.close(fig); print('wrote new-multiview-input.png', flush=True)


def fig_fov(out, npz):
    from sketch_depth.design_sketch import design_sketch
    d = np.load(npz)
    tiles, labels = [], []
    for depth, K, c2w, fov in zip(d['depth'], d['K'], d['c2w'], d['fov']):
        mask = depth > 0
        sk = design_sketch(depth.astype(np.float32), mask, K, c2w, None, np.random.default_rng(7), construction=False)
        tiles += [sk, depth_rgb(depth, mask)]
        labels += [f'FOV {np.degrees(fov):.0f}°', f'camera distance {np.linalg.norm(c2w[:3, 3]):.1f}']
    n = len(d['fov'])
    strip(tiles[0::2] + tiles[1::2], labels[0::2] + labels[1::2], out / 'new-fov-strip.png', rows=2)
    strip(tiles[0::2], labels[0::2], out / 'new-fov-sketches.png')


def fig_chart(out):
    views, order, normal = [2, 5, 12, 20], [79.43, 79.93, 80.43, 78.75], [34.21, 34.78, 33.52, 35.41]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, y, base, lab in ((axes[0], order, 78.73, 'Ordering accuracy (%)'), (axes[1], normal, 36.96, 'Normal error (°)')):
        ax.axhline(base, color='#888888', lw=1, ls='--'); ax.text(20.3, base, '4 neighbouring\n(baseline)', fontsize=7, va='center', color='#666666')
        ax.plot(views, y, '-o', color='#0072B2', lw=2, ms=5)
        for x, v in zip(views, y):
            ax.annotate(f'{v:.1f}', (x, v), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7.5, color=INK)
        ax.set_xticks(views); ax.set_xlabel('Spread views per object'); ax.set_title(lab, loc='left', fontsize=9.5)
        ax.spines[['top', 'right']].set_visible(False); ax.margins(y=.25); ax.set_xlim(0, 26)
    fig.tight_layout(); fig.savefig(out / 'new-views-chart.png'); fig.savefig(out / 'new-views-chart.pdf'); plt.close(fig)
    print('wrote new-views-chart', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/poster/assets'); ap.add_argument('--fov-npz')
    ap.add_argument('--only', nargs='+', default=['sources', 'augment', 'explain', 'views', 'fov', 'chart', 'rgb'])
    ap.add_argument('--picks', nargs=3, default=[OBJECT, '0', '0'], help='G-Objaverse id, ABO id or index, CAD2Sketch id or index')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    picks = [int(p) if p.isdigit() else p for p in args.picks]
    if 'chart' in args.only: fig_chart(out)
    if 'rgb' in args.only: fig_rgb(out)
    if 'sources' in args.only: fig_sources(out, picks)
    if 'explain' in args.only: fig_explain(out)
    if 'augment' in args.only: fig_augment(out)
    if 'views' in args.only: fig_views(out)
    if 'fov' in args.only and args.fov_npz: fig_fov(out, args.fov_npz)


if __name__ == '__main__':
    main()
