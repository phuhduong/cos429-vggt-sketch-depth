"""Expand the 1,000-object training split to 20,000 without changing held-out membership.

Two phases, because Adroit compute nodes have no internet access:

  fetch    (login node)  download RGB/camera/depth for the next candidates in the
                         frozen seed-20261207 shuffle used by the 1,000-object version.
  prepare  (Slurm CPU)   index + reference-geometry QC each fetched object, then freeze
                         ``shape-adaptation-20k-v1`` once 20,000 training objects pass.

Nesting: 500 ⊂ 1,000 ⊂ 20,000 training objects. Validation (20) and test (210)
membership is copied unchanged from ``shape-adaptation-1000-v1``. Candidates
0..1023 of the shared plan were already attempted for the 1,000 version; this
script continues from index 1024 in the same order, so no selection depends on
any evaluation result.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from sketch_depth.manifests import load_version, save_version
from sketch_depth.source import RECIPE, fetch_object

ROOT = Path('data')
PLAN = ROOT / 'adaptation1000-preparation/plan.json'
PARENT = ROOT / 'datasets/shape-adaptation-1000-v1'
WORK = ROOT / 'adaptation20k-preparation'
FIRST_NEW = 1024
VIEWS = '00000;00003;00001;00002'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def candidates():
    plan = json.loads(PLAN.read_text())
    assert plan['seed'] == 20261207
    return [{**r, 'views': VIEWS, 'split': 'train', 'notes': ''} for r in plan['candidates'][FIRST_NEW:]]


def fetch_one(row):
    marker = WORK / 'fetched' / f"{row['object_id']}.json"
    if marker.exists():
        return json.loads(marker.read_text())
    for attempt in range(3):
        try:
            fetch_object(ROOT, row); result = {'object_id': row['object_id'], 'ok': True}; break
        except Exception as e:
            if attempt == 2:
                result = {'object_id': row['object_id'], 'ok': False, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
            else:
                time.sleep(3 * (attempt + 1))
    write(marker, result)
    return result


def fetch(count, workers, skip=0):
    rows = candidates()[skip:count]
    ok = failed = 0; started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(fetch_one, rows)):
            ok += result['ok']; failed += not result['ok']
            if (i + 1) % 200 == 0 or i + 1 == len(rows):
                rate = (i + 1) / max(time.time() - started, 1e-6)
                write(WORK / 'fetch-progress.json', {'attempted': i + 1, 'requested': len(rows), 'ok': ok,
                                                      'failed': failed, 'objects_per_second': rate})
                print(f'fetched {i+1}/{len(rows)} ok={ok} failed={failed} {rate:.2f} obj/s', flush=True)


def prepare_one(row):
    import cv2
    cv2.setNumThreads(1)
    from sketch_depth.source import prepare_object
    cached = WORK / 'objects' / f"{row['object_id']}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    fetched = WORK / 'fetched' / f"{row['object_id']}.json"
    status = json.loads(fetched.read_text()) if fetched.exists() else None
    if not status or not status['ok']:
        row = {**row, 'split': 'excluded', 'notes': 'Download failed: ' + (status or {}).get('error', 'not fetched')[:300]}
        result = {'row': row, 'error': row['notes']}
    else:
        try:
            index = prepare_object(ROOT, row)
            bad = [k for k, v in index['pair_checks'].items() if not v['passes']]
            if bad:
                row = {**row, 'split': 'excluded', 'notes': 'Reference geometry/overlap QC failed: ' + ','.join(bad)}
            result = {'row': row, 'pair_checks': index['pair_checks']}
        except Exception as e:
            row = {**row, 'split': 'excluded', 'notes': f'Preparation failed: {type(e).__name__}: {str(e)[:300]}'}
            result = {'row': row, 'error': row['notes']}
    write(cached, result)
    return result


def prepare(workers, target):
    global TARGET, DEST
    TARGET = target
    DEST = ROOT / 'datasets' / f'shape-adaptation-{target // 1000}k-v1'
    if DEST.exists():
        rows, _ = load_version(DEST); assert sum(r['split'] == 'train' for r in rows) == TARGET
        print('Already frozen', DEST, flush=True); return
    old, info = load_version(PARENT)
    have = sum(r['split'] == 'train' for r in old)
    assert have == 1000
    pool_rows = [r for r in candidates() if (WORK / 'fetched' / f"{r['object_id']}.json").exists()]
    rows = [dict(r) for r in old]; accepted = have
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(prepare_one, pool_rows, chunksize=8)):
            row = dict(result['row'])
            if row['split'] == 'train' and accepted >= TARGET:
                row.update(split='excluded', notes=f'Prepared reserve beyond first {TARGET} training objects')
            elif row['split'] == 'train':
                accepted += 1
            rows.append(row)
            if (i + 1) % 500 == 0:
                write(WORK / 'prepare-progress.json', {'training_objects': accepted, 'target': TARGET,
                                                        'new_attempted': i + 1, 'fetched_available': len(pool_rows)})
                print(f'training {accepted}/{TARGET}; prepared {i+1}/{len(pool_rows)}', flush=True)
    write(WORK / 'prepare-progress.json', {'training_objects': accepted, 'target': TARGET,
                                            'new_attempted': len(rows) - len(old), 'fetched_available': len(pool_rows)})
    if accepted < TARGET:
        raise SystemExit(f'Only {accepted} training objects pass QC; fetch more candidates and rerun prepare.')
    for split in ('validation', 'test'):
        assert {r['object_id'] for r in rows if r['split'] == split} == {r['object_id'] for r in old if r['split'] == split}
    save_version(DEST.parent, DEST.name, rows, parent=info['version_hash'], seed=20261207, purpose='pilot', metadata={
        'training_objects': TARGET, 'validation_objects': 20, 'evaluation_objects': 210, 'nested_previous_training': 1000,
        'selection': f'All 1000 shape-adaptation-1000-v1 training objects plus the first {TARGET - 1000} passing reference-only QC '
                     'from the same seed-20261207 Daily-Used shuffle (candidates from index 1024); validation/test unchanged.',
        'sketch_recipe': RECIPE, 'views': [0, 3, 1, 2],
        'purpose_note': 'Exploratory data-scaling experiment, not a new blind final test.'})
    print('FROZEN', DEST, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch'); f.add_argument('--count', type=int, default=21000); f.add_argument('--workers', type=int, default=6); f.add_argument('--skip', type=int, default=0)
    p = sub.add_parser('prepare'); p.add_argument('--workers', type=int, default=16); p.add_argument('--target', type=int, default=10000)
    a = ap.parse_args()
    fetch(a.count, a.workers, a.skip) if a.cmd == 'fetch' else prepare(a.workers, a.target)


if __name__ == '__main__':
    main()
