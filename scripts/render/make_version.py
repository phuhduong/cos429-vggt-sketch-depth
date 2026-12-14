"""Freeze a dataset version for a render set (scripts/render), inheriting its parent's object splits.

Usage: python -m scripts.render.make_version --set c2sfov --parent data/datasets/cad2sketch-v1 --match c2sfix [--name c2sfov-v1]

Every parent object keeps its split (train/validation/test/excluded), so the fixed-FOV and FOV-varied
sets of one parent are object-for-object comparable with each other and with the parent. A parent
object is excluded if its render is missing or failed, or if its indexed views fail reprojection QC.
Render stems: G-Objaverse objects are their Objaverse uid (= the parent's object_id); CAD2Sketch
objects are the release folder id (the parent's source_id 'cad2sketch/<id>').

--match OTHER_SET pairs a fixed-FOV set with its FOV-varied twin: an object excluded from either is excluded
from both (a 22 deg -> 37 deg view pair can fail the 80%-within-2% reprojection bar from pixel sampling on
grazing surfaces alone), so the two versions hold exactly the same objects and differ only in field of view.
"""
import argparse
import json
import math
from pathlib import Path

from sketch_depth.manifests import load_version, save_version

ROOT = Path('data')


def stem_of(row, parent_loader):
    if parent_loader in ('cad2sketch', 'abo'):
        return row['source_id'].split('/', 1)[1]
    if parent_loader == 'gobjaverse':
        return row['object_id']
    raise ValueError(f'No render-stem rule for parent loader {parent_loader!r}')


def render_status(name, stem, root=ROOT):
    """(note, views) for one object of a render set; note is '' when it is usable."""
    index = Path(root) / 'index' / f'{name}_{stem}.json'
    if not index.exists():
        return 'Render missing or failed', '0;1;2;3'
    idx = json.loads(index.read_text())
    views = ';'.join(str(int(v)) for v in idx['views'])
    if not all(c['passes'] for c in idx['pair_checks'].values()):
        return 'Reference geometry/overlap QC failed', views
    return '', views


def build_rows(name, parent_rows, parent_loader, root=ROOT, match=None):
    rows = []
    for r in parent_rows:
        stem = stem_of(r, parent_loader)
        oid = f'{name}_{stem}'
        note = r['notes'] if r['split'] == 'excluded' else ''
        status, views = render_status(name, stem, root)
        note = note or status
        if match and not note:
            other, _ = render_status(match, stem, root)
            note = f'Paired set {match}: {other}' if other else ''
        rows.append({'object_id': oid, 'source_id': f'{name}/{stem}', 'category': r['category'],
                     'split': 'excluded' if note else r['split'], 'views': views, 'notes': note})
    return rows


def fov_summary(rows, root=ROOT):
    fovs = []
    for r in rows:
        if r['split'] == 'excluded':
            continue
        for v in r['views'].split(';'):
            meta = Path(root) / 'raw' / r['source_id'] / 'campos_512_v4' / f'{int(v):05d}' / f'{int(v):05d}.json'
            fovs.append(math.degrees(json.loads(meta.read_text())['x_fov']))
    fovs.sort()
    if not fovs:
        return {}
    return {'views': len(fovs), 'min_deg': round(fovs[0], 2), 'median_deg': round(fovs[len(fovs) // 2], 2),
            'max_deg': round(fovs[-1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True); ap.add_argument('--parent', required=True); ap.add_argument('--name')
    ap.add_argument('--match', help='paired render set; objects excluded from either are excluded from both')
    args = ap.parse_args()
    parent_rows, info = load_version(args.parent)
    parent_loader = info.get('metadata', {}).get('loader', 'gobjaverse')
    rows = build_rows(args.set, parent_rows, parent_loader, match=args.match)
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation', 'test', 'excluded')}
    lost = sum(1 for p, r in zip(parent_rows, rows) if p['split'] != 'excluded' and r['split'] == 'excluded')
    fov = 'fixed 39.6 deg (G-Objaverse campos_512_v4)' if args.set.endswith('fix') else 'U(15, 55) deg per view, dolly zoom'
    name = args.name or f'{args.set}-v1'
    save_version(ROOT / 'datasets', name, rows, parent=info['version_hash'], seed=info['seed'], purpose=info['purpose'],
                 metadata={**counts, 'loader': args.set, 'layout': 'campos_512_v4', 'parent_version': info.get('name'),
                           'render': 'scripts/render/render_views.py (Blender, BVH ray cast)', 'field_of_view': fov,
                           'fov_observed': fov_summary(rows), 'lost_from_parent': lost, 'paired_with': args.match,
                           'splits': 'inherited from the parent version, object for object'})
    print(name, counts, 'lost from parent:', lost, flush=True)


if __name__ == '__main__':
    main()
