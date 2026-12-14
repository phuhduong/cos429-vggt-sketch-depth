"""Export every experiment's evaluation results into results/ (small, committed), from all hosts.

Usage (on the Mac, from the repo root):  python -m scripts.export_results [--out results]

Writes:
  results/all-results.json     every arm on every host (collections as in scripts/wandb_sync.py): its runs
                               (id, status), complete results files flattened to group/metric values,
                               DifferSketching peeks, and the sketch-data headline row (once DONE)
  results/sketchdata.md        headline table of finished sketch-data arms vs pretrained, plus the
                               scored 10k-step checkpoints (~/vggt-sketch-checkpoints/leaderboard.json)
  results/checkpoint-leaderboard.json, results/calibration/*.json
Training curves are not exported (see W&B); checkpoints stay in ~/vggt-sketch-checkpoints.
"""
import argparse
import json
import time
from pathlib import Path

from scripts.wandb_sync import COLLECTIONS, LEADERBOARD, fetch

HEAD = ['DS depth sel order', 'DS depth hel order', 'DS depth sel absrel', 'DS depth sel normal',
        'DS point sel order', 'OS v1 order', 'OS v2 order', 'in-dom absrel', 'in-dom normal']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results')
    ap.add_argument('--hosts', nargs='+', default=['adroit', 'aws', 'aws2', 'aws3', 'ionic', 'mac'])
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    everything = {'exported': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'hosts': {}}
    old = out / 'all-results.json'
    previous = json.loads(old.read_text())['hosts'] if old.exists() else {}
    for host in args.hosts:
        cols = [c for c, hs in COLLECTIONS if host in hs]
        data = fetch(host, cols, {}, {}, no_lines=True) if cols else None
        if data is None:
            if host in previous:  # host unreachable: keep its last export instead of dropping its runs
                everything['hosts'][host] = previous[host]
                print(f'{host}: kept previous export ({len(previous[host])} arms)', flush=True)
            continue
        everything['hosts'][host] = {ad: {'collection': a['collection'], 'arm': a['arm'],
                                          'runs': {d: {'run_id': r['run_id'], 'status': r['status']} for d, r in a['runs'].items()},
                                          'results': {Path(k).relative_to(ad).as_posix(): v['values'] for k, v in a['results'].items()},
                                          'peeks': a['peeks'], 'final': a['final']}
                                     for ad, a in sorted(data.items())}
        print(f'{host}: {len(data)} arms', flush=True)
    (out / 'all-results.json').write_text(json.dumps(everything, indent=1, sort_keys=True) + '\n')

    finals = {a['arm']: a['final'] for arms in everything['hosts'].values() for a in arms.values() if a['final']}
    pre = finals.get('pretrained', {})
    lines = [f"# Sketch-data experiments (exported {everything['exported']})", '',
             'Finished arms; deltas vs pretrained in parentheses. DS = DifferSketching (sel = selection split, hel = held-out), '
             'OS = OpenSketch, in-dom = in-domain test set. Ordering in %, normals in degrees.', '',
             '| arm | ' + ' | '.join(HEAD) + ' |', '|' + '---|' * (len(HEAD) + 1)]
    for arm in ['pretrained'] + sorted(a for a in finals if a != 'pretrained'):
        row = finals[arm]; cells = []
        for k in HEAD:
            v = row.get(k)
            fmt = '.4f' if 'absrel' in k else '.2f'
            cells.append('–' if v is None else f'{v:{fmt}}' + (f' ({v - pre[k]:+{fmt}})' if arm != 'pretrained' and pre.get(k) is not None else ''))
        lines.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    board = json.loads(LEADERBOARD.read_text()) if LEADERBOARD.exists() else {}
    if board:
        public = {k: {f: v for f, v in e.items() if f != 'path'} for k, e in board.items()}  # local paths stay out
        (out / 'checkpoint-leaderboard.json').write_text(json.dumps(public, indent=1, sort_keys=True) + '\n')
        lines += ['', '## Scored training checkpoints (DifferSketching selection split, depth head)', '',
                  '| arm | step | ordering | AbsRel | normal error |', '|---|---|---|---|---|']
        for v in sorted(board.values(), key=lambda v: (v['arm'], v['step'])):
            d = v['scores']['depth']
            lines.append(f"| {v['arm']} | {v['step']} | {100 * d['ordering_accuracy']:.2f} | {d['absrel']:.4f} | {d['normal_mean_deg']:.2f} |")
    peeks = [(a['arm'], int(s), p['depth']) for arms in everything['hosts'].values() for a in arms.values() for s, p in a['peeks'].items()]
    if peeks:
        lines += ['', '## Mid-training peeks (DifferSketching selection split, depth head)', '',
                  '| arm | step | ordering | AbsRel | normal error |', '|---|---|---|---|---|']
        for arm, step, d in sorted(set((a, s, json.dumps(d)) for a, s, d in peeks)):
            d = json.loads(d)
            lines.append(f"| {arm} | {step} | {100 * d['ordering_accuracy']:.2f} | {d['absrel']:.4f} | {d['normal_mean_deg']:.2f} |")
    (out / 'sketchdata.md').write_text('\n'.join(lines) + '\n')
    cal = Path('runs/sketchdata/calibration')
    if cal.exists():
        (out / 'calibration').mkdir(exist_ok=True)
        for f in cal.glob('*.json'):
            c = json.loads(f.read_text()); c.pop('rows', None)  # per-sample rows stay out
            (out / 'calibration' / f.name).write_text(json.dumps(c, indent=1) + '\n')


if __name__ == '__main__':
    main()
