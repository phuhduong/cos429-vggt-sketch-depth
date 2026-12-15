"""Poster-size training-loss figure from results/training-curves/*.csv (drawn at its printed size, 762bp wide)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / 'results' / 'training-curves', ROOT / 'docs' / 'poster' / 'assets'
INK = '#222222'
RUNS = [('E3', 'G-Objaverse', '#000000'), ('E9', 'Three-source mix', '#E69F00'),
        ('H1', 'Mix + augmentation', '#0072B2'), ('H1s2', 'Same, second seed', '#56B4E9'),
        ('D2', 'Mix + aug. + line loss', '#D55E00'), ('H5', 'Varied FOV + aug.', '#009E73'),
        ('H8', 'Varied FOV, mix, aug., line loss', '#CC79A7')]
PANELS = [('loss_reg_depth', 'Depth regression', True), ('loss_grad_depth', 'Depth gradient', True),
          ('loss_line', 'Line consistency', False)]


def load(run, key):
    rows = list(csv.DictReader(open(SRC / f'{run}.csv')))
    pts = [(int(r['step']), float(r[key])) for r in rows if r.get(key) not in (None, '')]
    if len(pts) < 10:
        return None
    x, y = map(np.array, zip(*pts))
    k = 10  # 10 blocks of 100 updates
    return x[k - 1:], np.convolve(y, np.ones(k) / k, mode='valid')


def main():
    plt.rcParams.update({'font.size': 15, 'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK})
    fig, axes = plt.subplots(1, 3, figsize=(762 / 72, 256 / 72))
    for ax, (key, title, log) in zip(axes, PANELS):
        for run, label, colour in RUNS:
            d = load(run, key)
            if d is not None:
                ax.plot(d[0] / 1000, d[1] * (1 if log else 1000), color=colour, lw=2, label=label)
        if log:
            ax.set_yscale('log')
        else:
            ax.set_ylim(1.5, 3.0)
            ax.text(.97, .93, r'×10$^{-3}$', transform=ax.transAxes, ha='right', va='top')
        ax.set_title(title, fontsize=17, loc='left', pad=8)
        ax.set_xlabel('Training step (thousands)')
        ax.set_xticks([0, 25, 50]); ax.grid(alpha=.25, which='both')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=15, handlelength=1.6,
               columnspacing=1.4, bbox_to_anchor=(.5, 0))
    fig.tight_layout(rect=(0, .29, 1, 1), w_pad=1.2)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'new-training-losses-poster.{ext}', dpi=300)
    print('wrote new-training-losses-poster')


if __name__ == '__main__':
    main()
