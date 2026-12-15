"""Render the four analytical figures for the Princeton COS 429 poster.

Run python plots.py to rebuild assets/sketch-results.pdf from data/.
Inputs correspond to cos429-vggt-sketch-depth at 970214e93920cc9e84ffc9ef597a76e4f2f46950.
Data definitions, figure numbering and source references are in README.md.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'


def read(name):
    with (DATA / name).open(newline='') as src:
        return list(csv.DictReader(src))


PLOT_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 16.5, 'pdf.fonttype': 42,
    'text.color': '#171717', 'axes.labelcolor': '#151515',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 1.2, 'axes.labelpad': 5, 'axes.edgecolor': '#222222',
    'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
    'xtick.major.size': 5, 'ytick.major.size': 5,
    'xtick.major.pad': 4, 'ytick.major.pad': 4, 'axes.axisbelow': True,
    'path.simplify': False, 'savefig.dpi': 220,
}

orange, blue, green = '#c34700', '#2265a4', '#008065'
purple = '#874789'


def canvas(w, h):
    return plt.figure(figsize=(w / 72, h / 72))


def record(pdf, fig):
    pdf.savefig(fig, facecolor='white')
    plt.close(fig)


def vacuum(pdf):
    """Place the 34 single-view F3 predictions on the two original drawings."""
    fig = canvas(744, 200)
    meta = json.loads((DATA / 'landmarks.json').read_text(encoding="utf-8"))
    cm = mpl.colormaps['viridis_r']
    for j, k in enumerate('AB'):
        r = meta[k]
        src = DATA / f'freehand-{k}.png'
        assert hashlib.sha256(src.read_bytes()).hexdigest() == r['sha256']
        img = plt.imread(src)
        xy = np.asarray(r['points_2D_sketch'])
        z = np.array(r['single_depth'])
        assert img.shape[: 2] == (r['size'],) * 2 and xy.shape == (len(z), 2)
        assert len(z) == (15, 19)[j]
        # A single scale *within* each image. Depth outputs here are relative.
        c = (z - z.min()) / np.ptp(z)
        ax = fig.add_axes([0.005 + 0.39 * j, 0.131, 0.382, 0.863])
        ax.imshow(img, interpolation='none')
        ax.scatter(*xy.T, c=cm(c), s=85, lw=1, edgecolor='#101010')
        y, x = np.nonzero(img[: , : , :3].mean(2) < 0.97)
        p = 9
        ax.set_xlim(x.min() - p, x.max() + p)
        ax.set_ylim(y.max() + p, y.min() - p)
        ax.set_axis_off()
        fig.text(0.196 + 0.39 * j, 0.017, f'View {j + 1}', va='bottom', ha='center', fontsize=18)
    fig.text(0.891, 0.74, 'Predicted\ndepth', va='center', ha='center', fontsize=18)
    cb = fig.add_axes([0.814, 0.446, 0.154, 0.077])
    cb.imshow(np.linspace(0, 1, 256)[None, :], cmap=cm, aspect='auto', interpolation='bilinear')
    cb.set_xticks([])
    cb.set_yticks([])
    for edge in cb.spines.values():
        edge.set_visible(True)
        edge.set_linewidth(0.65)
    for x, label, ha in [(0.814, 'Near', 'left'), (0.968, 'Far', 'right')]:
        fig.text(x, 0.40, label, va='top', ha=ha, fontsize=17)
    record(pdf, fig)


def scatter(pdf, scores):
    """Plot final scores and five paired differences from E3."""
    fig = canvas(890, 222)
    ax = fig.add_axes([0.079, 0.247, 0.416, 0.716])
    ax.set_xlim(72, 84)
    ax.set_ylim(28, 40.9)
    ax.set_xticks(np.arange(72, 85, 3))
    ax.set_yticks(np.arange(28, 41, 4))
    ax.set_xlabel('Ordering accuracy (%)', fontsize=18)
    ax.set_ylabel('Normal error (°)', fontsize=18)
    ax.grid(axis='y', color='#dadada', lw=0.9)

    def pt(k):
        return float(scores[k]['held_depth']), float(scores[k]['hel_norm_depth'])

    # Label the same four reference configurations as the main comparison.
    special = {
        'pretrained': ('Pretrained VGGT', '#171717', 's', (73.38, 37.73), 'left'),
        'E3': ('G-Objaverse', blue, 'D', (78.8, 40.05), 'left'),
        'D2': ('Line loss', orange, '^', (83.93, 38.45), 'right'),
        'H8': ('Varied perspective + line loss', green, 'v', (80.15, 28.9), 'right'),
    }
    xy = np.array([pt(k) for k in sorted(scores) if k not in special])
    ax.scatter(*xy.T, s=67, facecolor='#748291', edgecolors='white', lw=0.8, zorder=3)
    for k, (title, color, shape, offset, ha) in special.items():
        x, y = pt(k)
        ax.scatter([x], [y], c=color, marker=shape, s=133, edgecolors='white', lw=1.05, zorder=5)
        ax.annotate(title, xy=(x, y), xytext=offset, ha=ha, va='center', color=color, fontsize=15.9,
            arrowprops=dict(arrowstyle='-', color=color, linewidth=1.35, shrinkA=2, shrinkB=7,
                            relpos=(1 if ha == 'right' else 0, 0.5)), zorder=6)
    assert sum(len(c.get_offsets()) for c in ax.collections) == 39

    ab = {r['run']: r for r in read('ablation.csv')}
    ax2 = fig.add_axes([0.703, 0.247, 0.222, 0.716])
    ax2.set_xlim(-1.2, 4.6)
    ax2.set_ylim(-0.45, 4.52)
    ax2.axvline(0, color='#303030', lw=1.25, ls='--')
    ax2.set_xticks([-1, 0, 1, 2, 3, 4])
    ax2.set_yticks([])
    ax2.spines['left'].set_visible(False)
    comparisons = [
        ('E9', 'Three sources'), ('G6', 'Five augmentations'), ('G5', 'Hatching only'),
        ('E12', 'Twice the objects'), ('V20', '20 views per object'),
    ]
    for i, (k, title) in enumerate(comparisons):
        r = ab[k]
        mean, lo, hi = [float(r[f]) for f in ['change_pp', 'lo95', 'hi95']]
        assert abs(mean - pt(k)[0] + pt('E3')[0]) < 1e-7
        ax2.errorbar(mean, 4 - i, xerr=[[mean - lo], [hi - mean]], color=blue, capsize=4.3, capthick=1.7,
                     elinewidth=2.1, fmt='o', markersize=8.3)
        ax2.text(-1.37, 4 - i, title, va='center', ha='right', fontsize=15.8)
        ax2.text(4.81, 4 - i, f'{mean:+.2f}', va='center', ha='left', fontsize=16.5)
    fig.text(0.77, 0.028, 'Ordering gain over G-Objaverse alone (pp)', va='bottom', ha='center', fontsize=17.3)
    record(pdf, fig)


def losses(pdf):
    """Average ten adjacent 100-update windows for every point."""
    fig = canvas(890, 225)
    labels = {
        'E3': ('G-Objaverse', blue, '-'), 'E9': ('Three sources', purple, '--'),
        'H1': ('Augmented mix', '#75848a', '-'), 'H1s2': ('Augmented mix, seed 2', '#455763', ':'),
        'H5': ('G-Objaverse, varied perspective', '#938026', '-.'),
        'D2': ('Line loss', orange, '-'), 'H8': ('Varied perspective + line loss', green, '--'),
    }
    hist = {k: read(k + '.csv') for k in labels}
    count = 0
    for j, (key, title, ticks, ylim) in enumerate([
         ('loss_reg_depth', 'Depth regression', [10, 20, 30], (8.4, 32)),
         ('loss_grad_depth', 'Depth gradient', [5, 10, 15], (3.4, 18)),
         ('loss_line', 'Line consistency', [2, 3, 4, 5], (1.35, 5.2))]):
        ax = fig.add_axes([0.075 + 0.339 * j, 0.444, 0.223, 0.415])
        ax.set_title(title, fontsize=18, pad=5)
        ax.set_xlim(0, 50)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 25, 50], labels=['0', '25k', '50k'])
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda x, pos, idx=j: f'{x / 1000:.3f}' if idx > 0 else f'{x / 1000:.2f}'
        ))
        ax.grid(axis='y', color='#dddddd', lw=0.9)
        for k in ['H5', 'H1', 'H1s2', 'E3', 'E9', 'D2', 'H8']:
            if j == 2 and k not in ('D2', 'H8'):
                continue
            _, color, style = labels[k]
            rows = hist[k]
            assert [int(r['step']) for r in rows] == list(range(100, 50001, 100))
            pts = np.array([float(r[key]) for r in rows]).reshape(50, 10).mean(axis=1) * 1000
            assert ylim[0] < min(pts) <= max(pts) < ylim[1]
            ax.plot(np.arange(1, 51), pts, lw=2.35, ls=style, color=color)
            count += len(pts)
    assert count == 800
    for j, keys in enumerate([['E3', 'E9', 'H1', 'H1s2'], ['H5', 'D2', 'H8']]):
        lines = [Line2D([], [], label=labels[k][0], color=labels[k][1], ls=labels[k][2], lw=2.6) for k in keys]
        fig.legend(handles=lines, loc='center', bbox_to_anchor=(0.5, 0.179 - 0.119 * j),
                   ncol=len(lines), frameon=False, handlelength=2.05, columnspacing=1.42, handletextpad=0.42, fontsize=16.6)
    record(pdf, fig)


def context(pdf, scores):
    """Compare one and two inputs while holding the scored drawing fixed."""
    fig = canvas(762, 205)
    configs = [r for r in scores.values() if r['syn_depth_1']]
    assert len(configs) == 19
    for j, h in enumerate(['depth', 'point']):
        ax = fig.add_axes([0.169 + 0.418 * j, 0.294, 0.316, 0.567])
        ax.set_title(['Depth head', 'Point head'][j], fontsize=18.2, pad=7)
        ax.set_xlim(-3.2, 10.3)
        ax.set_ylim(-0.47, 2.47)
        ax.set_xticks([-2, 0, 2, 4, 6, 8, 10])
        ax.axvline(0, color='#333333', lw=1.1, ls='--')
        ax.set_yticks([2, 1, 0], ['Synthetic', 'View 1', 'View 2'] if not j else [])
        ax.tick_params(axis='y', length=0, pad=8, labelsize=17.5)
        ax.spines['left'].set_visible(False)
        for i, ds in enumerate(('syn', 'osA', 'osB')):
            d = np.sort([float(r[f'{ds}_{h}_2']) - float(r[f'{ds}_{h}_1']) for r in configs])
            n = sum(d > 0)
            assert n == [[19, 14, 1], [19, 18, 2]][j][i]
            # Within-row offsets keep coincident points visible. The horizontal
            # coordinate of every marker is the exact measured difference.
            y = 2 - i
            colors = [blue, orange, green]
            ax.hlines(y, -3.2, 10.3, color='#dadada', lw=1.05, zorder=1)
            used = []
            for x in d:
                candidates = np.asarray([0, 0.14, -0.14, 0.28, -0.28, 0.395, -0.395])
                # Convert offsets to plot points to find a free position.
                dist = [
                    min((((x - x0) * 17.1)**2 + ((q - y0) * 39.5)**2 for x0, y0 in used), default=5000)
                    for q in candidates
                ]
                free = [idx for idx, v in enumerate(dist) if v >= 30]
                used.append((x, candidates[free[0] if free else np.argmax(dist)]))
            ax.scatter(d, y + np.array([z[1] for z in used]), s=36,
                       color=colors[i], edgecolors='white', linewidths=0.5, zorder=4)
            ax.text(10.85, y, f'{n}/19', va='center', ha='left', fontsize=16.5)
        assert sum(len(c.get_offsets()) for c in ax.collections if hasattr(c, 'get_sizes')) == 57
    fig.text(0.547, 0.025, 'Change in ordering accuracy (percentage points)', fontsize=17.5, ha='center', va='bottom')
    record(pdf, fig)


def main():
    scores = {r['arm']: r for r in read('final_scores.csv')}
    assert len(scores) == 39
    metadata = {'Title': 'Sketch depth | COS 429 experimental figures', 'CreationDate': None}
    output = ROOT / 'assets' / 'sketch-results.pdf'
    with mpl.rc_context(PLOT_STYLE), PdfPages(output, metadata=metadata) as pdf:
        vacuum(pdf)
        scatter(pdf, scores)
        losses(pdf)
        context(pdf, scores)


if __name__ == '__main__':
    main()
