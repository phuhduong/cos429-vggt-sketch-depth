"""One table of the headline numbers for finished sketch-data arms (runs/sketchdata/<arm>).

Usage: python scripts/summarize_sketchdata.py [ARM ...]   (default: every arm with a DONE marker)
"""
import json
import sys
from pathlib import Path

ROOT = Path('runs/sketchdata')


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def row(arm):
    d = ROOT / arm
    out = {'arm': arm}
    ds = load(d / 'differsketching/results.json')
    if ds and ds.get('complete'):
        for head in ('depth', 'point'):
            for split in ('selection', 'heldout'):
                g = ds['groups'][head][f'split={split}']
                out[f'DS {head} {split[:3]} order'] = 100 * g['ordering_accuracy']['value']
            g = ds['groups'][head]['split=selection']
            out[f'DS {head} sel absrel'] = g['absrel']['value']
            out[f'DS {head} sel normal'] = g['normal_mean_deg']['value']
    for view in ('v1', 'v2'):
        os_ = load(d / f'opensketch-{view}/results.json')
        if os_ and os_.get('complete'):
            out[f'OS {view} order'] = 100 * os_['groups']['depth/1view']['object_macro_accuracy']
    ind = load(d / 'results.json')
    if ind and ind.get('complete'):
        g = ind['groups']['informative/depth/1view']
        out['in-dom absrel'] = g['absrel']['mean']
        out['in-dom normal'] = g['normal_mean_deg']['mean']
    return out


def main():
    arms = sys.argv[1:] or ['pretrained'] + sorted(
        p.parent.name for p in ROOT.glob('*/DONE') if p.parent.name != 'pretrained')
    rows = [row(a) for a in arms]
    cols = [c for c in dict.fromkeys(k for r in rows for k in r) if c != 'arm']
    base = rows[0] if rows and rows[0]['arm'] == 'pretrained' else None
    for c in cols:
        cells = []
        for r in rows:
            v = r.get(c)
            if v is None:
                cells.append(f"{r['arm']}=–")
                continue
            fmt = '.4f' if 'absrel' in c else '.2f'
            delta = ''
            if base is not None and r is not base and base.get(c) is not None:
                delta = f' ({v - base[c]:+{fmt}})'
            cells.append(f"{r['arm']}={v:{fmt}}{delta}")
        print(f'{c:24s} ' + '  '.join(cells))


if __name__ == '__main__':
    main()
