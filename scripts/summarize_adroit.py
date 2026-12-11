"""Summary table for the Adroit ablations (runs/adroit/*) -> output/adroit/summary.md + summary.json.

Per arm, on the 210 test objects: mean depth-order accuracy, AbsRel and normal error for
the depth and point heads (1 and 2 views); two-view cross-view reprojection error;
OpenSketch object-macro accuracy. Paired differences against the Adroit pretrained
baseline use an object bootstrap (2,000 resamples, seed 0). Single training seed per
arm unless the arm name says otherwise; evaluation objects were already inspected,
so this is exploratory.
"""
import json
from pathlib import Path
import numpy as np

RUNS = Path('runs/adroit')
OUT = Path('output/adroit')
METRICS = [('ordering_accuracy', 100, 'order %'), ('absrel', 100, 'AbsRel %'), ('normal_mean_deg', 1, 'normal °')]


def per_object(results, head, views, key):
    return {r['object_id']: r[key] for r in results['records']
            if r['head'] == head and r['views'] == views and key in r and r.get(key) is not None}


def boot(a, b, n=2000):
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids])
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(ids)


def main():
    arms = sorted(p.parent.name for p in RUNS.glob('*/DONE'))
    base = json.loads((RUNS / 'baseline/results.json').read_text())
    rows = {}
    for arm in arms:
        res = json.loads((RUNS / arm / 'results.json').read_text())
        human = json.loads((RUNS / arm / 'human/results.json').read_text())
        row = {}
        for head in ('depth', 'point'):
            for views in (1, 2):
                for key, scale, _ in METRICS:
                    a = per_object(res, head, views, key)
                    row[f'{head}/{views}v/{key}'] = scale * float(np.mean(list(a.values())))
                    if arm != 'baseline':
                        m, lo, hi, n = boot(a, per_object(base, head, views, key))
                        row[f'{head}/{views}v/{key}/delta'] = [scale * m, scale * lo, scale * hi, n]
        errs = [r['metrics']['native']['mean_pixel_error'] for r in res['reprojection'] if 'native' in r.get('metrics', {})]
        row['crossview_px_mean'], row['crossview_px_median'] = float(np.mean(errs)), float(np.median(errs))
        row['crossview_valid'] = len(errs)
        for g, v in human['groups'].items():
            row[f'opensketch/{g}'] = 100 * v['object_macro_accuracy']
        run = next((RUNS / arm).glob('*/run.json'), None)
        if run:
            meta = json.loads(run.read_text())
            row['gpu'] = meta.get('runtime', {}).get('gpu')
            row['trainable_parameters'] = meta.get('trainable_parameters')
        rows[arm] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(rows, indent=2))

    def cell(row, k, fmt='{:.1f}'):
        v = row.get(k)
        d = row.get(k + '/delta')
        if v is None:
            return '–'
        if not d:
            return fmt.format(v)
        sig = '*' if d[1] > 0 or d[2] < 0 else ''
        return f"{fmt.format(v)} ({d[0]:+.1f}{sig})"

    lines = ['# Adroit ablations: Informative Drawings, 210 test objects', '',
             'Values are means over objects; parentheses give the paired change vs the Adroit pretrained baseline, '
             '`*` = 95% object-bootstrap interval excludes zero. AbsRel in %, normals in degrees, cross-view in pixels '
             '(two views, depth unprojected with predicted cameras). OpenSketch = object-macro landmark ordering accuracy (%). '
             'Exploratory: reused evaluation objects, one seed per arm unless named.', '']
    for head in ('depth', 'point'):
        lines += [f'## {head} head', '',
                  '| arm | 1v order | 1v AbsRel | 1v normal | 2v order | 2v normal | cross-view mean / median | OpenSketch 1v | OpenSketch 2v |',
                  '|---|---|---|---|---|---|---|---|---|']
        for arm, r in rows.items():
            lines.append(f"| {arm} | {cell(r, f'{head}/1v/ordering_accuracy')} | {cell(r, f'{head}/1v/absrel', '{:.2f}')} | "
                         f"{cell(r, f'{head}/1v/normal_mean_deg')} | {cell(r, f'{head}/2v/ordering_accuracy')} | "
                         f"{cell(r, f'{head}/2v/normal_mean_deg')} | {r['crossview_px_mean']:.1f} / {r['crossview_px_median']:.1f} | "
                         f"{r.get(f'opensketch/{head}/1view', float('nan')):.1f} | {r.get(f'opensketch/{head}/2view', float('nan')):.1f} |")
        lines.append('')
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
