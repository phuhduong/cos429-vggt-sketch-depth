"""E11 data: 12 views per training object of shape-adaptation-10k-v1 instead of 4.

G-Objaverse renders 40 views per object (0-23: a ring every 15 deg; 24 repeats 0; 25/26 top/bottom;
27-38: a lower ring every 30 deg; 39 repeats 27). v1 uses views 0-3, a 45 deg wedge on one side. This
takes every second view of the main ring (0, 2, ..., 22): 12 views, 30 deg apart, all the way round.
Top/bottom views are left out: nobody sketches an object from directly above or below.

Only train rows change; validation/test keep v1's 4 views so in-domain evaluation stays comparable with E3.
Each object's index keeps its existing views first, in the same order, so the pair checks every existing
version relies on are unchanged; the new views are appended.

    python -m scripts.gobj_more_views download   # ~300k files, resumable
    python -m scripts.gobj_more_views index      # rebuild per-object indexes (CPU)
    python -m scripts.gobj_more_views version    # write data/datasets/shape-adaptation-10k-v2-12view
"""
import argparse
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

from sketch_depth.manifests import load_version, save_version, safe_id
from sketch_depth.source import BASE, download, prepare_object

ROOT = Path(os.environ.get('GOBJ_ROOT', 'data'))  # GOBJ_ROOT=data20: a separate index for the V20 arm
PARENT = 'shape-adaptation-10k-v1'
# Defaults build E11 (12 views). Other view sets (the V series) come from the environment, which pool workers
# inherit: GOBJ_VIEWS=0,12 GOBJ_NAME=shape-adaptation-10k-v2-2view python -m scripts.gobj_more_views version
NAME = os.environ.get('GOBJ_NAME', 'shape-adaptation-10k-v2-12view')
VIEWS = [f'{int(v):05d}' for v in os.environ['GOBJ_VIEWS'].split(',')] if os.environ.get('GOBJ_VIEWS') \
    else [f'{v:05d}' for v in range(0, 24, 2)]


def train_rows():
    rows, _ = load_version(ROOT / 'datasets' / PARENT)
    return rows, [r for r in rows if r['split'] == 'train']


def cmd_download(workers):
    _, rows = train_rows()
    jobs = []
    for r in rows:
        for v in VIEWS:
            for ext in ('.json', '.png', '_nd.exr'):
                rel = f"{r['source_id']}/campos_512_v4/{v}/{v}{ext}"
                if not (ROOT / 'raw' / rel).exists():
                    jobs.append((f'{BASE}/objaverse/{rel}', ROOT / 'raw' / rel))
    print(f'{len(jobs)} files to fetch for {len(rows)} objects', flush=True)
    t, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(download, url, dest): url for url, dest in jobs}
        for f in as_completed(futures):
            done += 1
            if f.exception():
                failed.append(futures[f])
                if len(failed) <= 5 or len(failed) % 1000 == 0:
                    print(f'failed {futures[f]}: {type(f.exception()).__name__}: {f.exception()}', flush=True)
            if done % 5000 == 0:
                rate = done / (time.time() - t)
                print(f'{done}/{len(jobs)} files, {len(failed)} failed, {rate:.0f}/s, '
                      f'~{(len(jobs) - done) / rate / 60:.0f} min left', flush=True)
    print(f'download finished: {done - len(failed)} ok, {len(failed)} failed (re-run to retry)', flush=True)
    return not failed


def _index(row):
    old = json.loads((ROOT / 'index' / f"{safe_id(row['object_id'])}.json").read_text())
    have = list(old['views'])
    order = have + [v for v in VIEWS if v not in have]
    if order == have:
        return row['object_id'], 'unchanged'
    try:
        prepare_object(ROOT, {**row, 'views': ';'.join(order)})
        return row['object_id'], 'ok'
    except Exception as e:  # a view that fails QC: keep the old index, drop the object to v1's views
        return row['object_id'], f'error: {e}'


def cmd_index(workers):
    _, rows = train_rows()
    with Pool(workers) as pool:
        results = dict(pool.imap_unordered(_index, rows, chunksize=16))
    errors = {k: v for k, v in results.items() if v.startswith('error')}
    (ROOT / 'datasets' / f'{NAME}-index-errors.json').write_text(json.dumps(errors, indent=1))
    print(f'indexed {len(results)} objects; {len(errors)} kept at their old views', flush=True)


def cmd_version():
    rows, _ = load_version(ROOT / 'datasets' / PARENT)
    info = json.loads((ROOT / 'datasets' / PARENT / 'version.json').read_text())
    out, widened = [], 0
    for r in rows:
        if r['split'] == 'train':
            have = json.loads((ROOT / 'index' / f"{safe_id(r['object_id'])}.json").read_text())['views']
            # Objects missing a requested view keep the requested views they have (never more than asked for).
            got = [v for v in VIEWS if v in have] or r['views'].split(';')
            widened += len(got) == len(VIEWS)
            r = {**r, 'views': ';'.join(got)}
        out.append(r)
    print(f'{widened} train objects have all {len(VIEWS)} views', flush=True)
    meta = {**info.get('metadata', {}), 'views_note': f'train rows: G-Objaverse views {",".join(str(int(v)) for v in VIEWS)} '
            f'({len(VIEWS)} views; {widened} objects complete); validation/test rows unchanged from the parent (4 views)'}
    dest = save_version(ROOT / 'datasets', NAME, out, parent=PARENT, seed=info.get('seed', 42),
                        purpose=info.get('purpose', 'heldout'), metadata=meta)
    print(f'{dest}: {widened} train objects with all {len(VIEWS)} views', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['download', 'index', 'version'])
    ap.add_argument('--workers', type=int, default=64)
    a = ap.parse_args()
    if a.step == 'download':
        raise SystemExit(0 if cmd_download(a.workers) else 1)
    cmd_index(a.workers) if a.step == 'index' else cmd_version()
