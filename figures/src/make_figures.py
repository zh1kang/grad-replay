"""Figures 2 to 6 as vector PDF and SVG. The numbers and their sources are in data.py.

Colour is the method and marker is the replay budget k, in every figure:
blue Gradient PPS, orange Attention PPS, purple UMBC Preselect, red Biased Top-K, dark grey exact, light grey frozen;
ring k=4, disc k=8, square k=16, diamond for a method without a budget.
Output: ../fig2_length_scaling to ../fig6_qasper_and_neff, .pdf and .svg.
"""
import shutil
import tempfile
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

import style
from data import *
from style import *

OUT = Path(__file__).resolve().parent.parent
COLOR = {'exact': GREY_800, 'pps': tone('blue', 600), 'attn': tone('yellow', 900), 'umbc': tone('purple', 600),
         'top': tone('red', 600), 'frozen': GREY_500}
MARKER = {None: 'D', 4: 'o', 8: 'o', 16: 's'}
SIZE = {None: 4.0, 4: 4.2, 8: 4.6, 16: 4.4}


def mark(k, color, size=None):
    """Marker style for budget k: k=4 is a ring, the others are solid."""
    return dict(marker=MARKER[k], markersize=size or SIZE[k], markeredgecolor=color, markeredgewidth=1.0,
                markerfacecolor='white' if k == 4 else color)


_style_swatch = style._swatch


def _swatch(fig, x, y, color, kind):
    """style.py's swatches, plus ('k', budget) for a budget's marker."""
    if not isinstance(kind, tuple):
        return _style_swatch(fig, x, y, color, kind)
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([(x + style.BOX / 2) / W], [y / H], linestyle='none', **mark(kind[1], color)))
    return style.BOX


style._swatch = _swatch


def column_legends(fig, axes, legends, rows, panel_height):
    """One legend above each column, for panels that compare different things. canvas(extra=...) reserves the
    height; the quantity moves down to its usual place against the panel."""
    for q in fig._style['quantities']:
        q.set_y(1 + style.GAP_QUANTITY_PANEL / panel_height)
    fit(fig)
    W, H = fig.get_size_inches()
    for ax, items in zip(axes[0], legends):
        p = ax.get_position()
        split = style._legend_rows(fig, items, p.width * W)
        if len(split) > rows:
            raise ValueError(f'{len(split)} legend rows, {rows} reserved')
        base = p.y1 * H + style.GAP_QUANTITY_PANEL + style.QUANTITY_H + style.GAP_LEGEND_QUANTITY
        for r, row in enumerate(split):
            style._legend_row(fig, row, p.x0 * W, base + (rows - 1 - r) * style.LEGEND_PITCH)


def export(fig, name):
    """name.pdf and name.svg, cropped to the ink. style.save() also writes a PNG, so it runs in a temporary folder."""
    with tempfile.TemporaryDirectory() as tmp:
        save(fig, Path(tmp) / name, flush=True)
        shutil.move(Path(tmp) / f'{name}.pdf', OUT / f'{name}.pdf')
    tb = fig.get_tightbbox(style._renderer(fig))
    box = Bbox([[0, tb.y0 - 0.02], [fig.get_size_inches()[0], tb.y1 + 0.02]])
    fig.savefig(OUT / f'{name}.svg', bbox_inches=box, pad_inches=0, metadata={'Date': None})
    style.plt.close(fig)


def fig2():
    methods = [('Gradient PPS', COLOR['pps']), ('Attention PPS', COLOR['attn']),
               ('UMBC Preselect', COLOR['umbc']), ('Biased Top-4', COLOR['top'])]
    budgets = [(f'k={k}', INK, ('k', k)) for k in (4, 8, 16)]
    fig, axes = canvas(panel_height=2.5, side=0, title='MuSiQue validation with fixed evidence',
                       legend=methods + budgets, quantity='F1 gap to exact training', xlabel='Document length')
    ax = axes[0, 0]
    for (m, k), gaps in VAL_GAP.items():
        pts = [(i, g) for i, g in enumerate(gaps) if g is not None]
        ax.plot(*zip(*pts), color=COLOR[m], zorder=3, **mark(k, COLOR[m]))
    ax.set_xticks(range(3), [f'{l} ({n} chunks)' for l, n in zip(LENGTHS, CHUNKS)])
    ax.set_xlim(0, 2)
    ax.set_ylim(-20, 1)
    y_values(ax, [-20, -15, -10, -5, 0], lambda v: f'{v:.0f}'.replace('-', '−'))
    room(ax, right_in=0.45, gap_in=0.3)
    export(fig, 'fig2_length_scaling')


def fig3():
    fig, axes = canvas(panel_height=1.75, side=0, ticks='left', title='MuSiQue 4× dev (2,417 questions)',
                       xlabel='F1 gap to checkpoint', extra=(-0.14, 0, 0, 0))
    ax = axes[0, 0]
    for i, (_, m, k, gap, lo, hi) in enumerate(OFFICIAL_4X):
        if lo is not None:
            ax.errorbar(gap, i, xerr=[[gap - lo], [hi - gap]], color=COLOR[m], linewidth=1.1, capsize=2.6,
                        capthick=1.1, zorder=3)
        ax.plot(gap, i, color=COLOR[m], linestyle='none', zorder=4, **mark(k, COLOR[m], 3.4))
    ax.set_yticks(range(len(OFFICIAL_4X)), [r[0] for r in OFFICIAL_4X])
    ax.set_ylim(len(OFFICIAL_4X) - 0.4, -0.6)
    ax.set_xticks([-20, -15, -10, -5, 0], ['−20', '−15', '−10', '−5', '0'])
    ax.set_xlim(-24, 0.8)
    ax.grid(axis='y', visible=False)
    ax.tick_params(length=0)
    ax.tick_params(axis='y', labelsize=TEXT_PT, labelcolor=INK, pad=5)
    export(fig, 'fig3_official_4x_dev')


def fig4():
    fig, axes = canvas(cols=2, panel_height=1.7, side=0, title='Training trajectories on MuSiQue 1×',
                       legend=[('Full', COLOR['exact']), ('Gradient PPS, k=4', COLOR['pps']),
                               ('Biased Top-4', COLOR['top'])],
                       quantity='Validation F1', xlabel='Training step')
    fig._style['quantities'][1].set_text('Distractor-to-support gradient norm ratio')
    for ax, key in zip(axes[0], ('f1', 'ratio')):
        for m, k in (('exact', None), ('pps', 4), ('top', 4)):
            ax.plot(AUTOPSY_STEPS, AUTOPSY[m][key], color=COLOR[m], zorder=3, **mark(k, COLOR[m], 3.2))
        ax.set_xticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 256)
    axes[0, 0].set_ylim(0, 36)
    y_values(axes[0, 0], [0, 10, 20, 30])
    axes[0, 1].set_ylim(1, 2.5)
    y_values(axes[0, 1], [1, 1.5, 2, 2.5], '{:.1f}')
    for ax, tag in zip(axes[0], ('(a)', '(b)')):
        room(ax)
        panel_label(ax, tag)
    export(fig, 'fig4_topk_autopsy')


def fig5():
    height, rows = 1.75, 2
    fig, axes = canvas(cols=2, panel_height=height, side=0, title='Training cost on an A100',
                       quantity='Step time (ms)', xlabel='Document length',
                       extra=(rows * style.LEGEND_PITCH + 0.07, 0, 0, 0))
    a, b = axes[0]
    fig._style['quantities'][1].set_text('Validation F1')
    b.set_xlabel('Training time (s)')

    stages = [('F', 'Encoder forward (F)', 200), ('R', 'Reader (R)', 400), ('B', 'Replay (B)', 600),
              ('S', 'Sampler (S)', 900)]
    a.bar([i - 0.2 for i in range(3)], STEP_CHECKPOINT, width=0.36, color=COLOR['exact'], zorder=3)
    base = [0, 0, 0]
    for key, _, grade in stages:
        a.bar([i + 0.2 for i in range(3)], STEP_PPS[key], bottom=base, width=0.36, color=tone('blue', grade), zorder=3)
        base = [x + y for x, y in zip(base, STEP_PPS[key])]
    a.set_xticks(range(3), LENGTHS)
    a.set_xlim(-0.45, 2.45)
    a.set_ylim(0, 1250)
    y_values(a, [0, 250, 500, 750, 1000, 1250])
    a.grid(axis='x', visible=False)
    room(a, right_in=0)
    panel_label(a, '(a) FLAN-T5-small, k=16', x=-0.45)

    for m, k, seconds, f1 in BASE_248M:
        b.plot(seconds, f1, linestyle='none', zorder=3, **mark(k, COLOR[m]))
    b.set_xticks([200, 400, 600, 800])
    b.set_xlim(200, 860)
    b.set_ylim(20, 50)
    y_values(b, [20, 30, 40, 50])
    room(b)
    panel_label(b, '(b) FLAN-T5-base, 4×')
    column_legends(fig, axes, [
        [('Checkpoint', COLOR['exact'], 'box')] + [(n, tone('blue', g), 'box') for _, n, g in stages],
        [('Gradient PPS, k=16', COLOR['pps'], ('k', 16)), ('Gradient PPS, k=8', COLOR['pps'], ('k', 8)),
         ('Attention PPS, k=8', COLOR['attn'], ('k', 8)), ('Checkpoint', COLOR['exact'], ('k', None)),
         ('Frozen', COLOR['frozen'], ('k', None))]], rows, height)
    export(fig, 'fig5_systems_and_scale')


def fig6():
    fig, axes = canvas(cols=2, panel_height=1.25, side=0, ticks='left',
                       title='QASPER dev subset and gradient concentration', xlabel='(a) F1',
                       extra=(-0.14, 0, 0, 0))
    a, b = axes[0]
    b.set_xlabel('')
    a.barh(range(len(QASPER)), [r[2] for r in QASPER], height=0.62, color=[COLOR[r[1]] for r in QASPER], zorder=3)
    b.barh(range(len(NEFF)), [r[1] for r in NEFF], height=0.62 * len(NEFF) / len(QASPER),
           color=tone('green', 600), zorder=3)
    a.set_xticks([0, 10, 20, 30])
    b.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
    for ax, rows in ((a, QASPER), (b, NEFF)):
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, ax.get_xticks()[-1])
        ax.grid(axis='y', visible=False)
        ax.tick_params(length=0)
        ax.tick_params(axis='y', labelsize=TEXT_PT, labelcolor=INK, pad=4)
    # A subscript's box is deeper than its ink, so as an axis name it would leave a white margin under the figure.
    # Placed by hand on the baseline of (a) and kept out of the crop box.
    fit(fig)
    size = fig.bbox.height
    top = a.xaxis.label.get_window_extent(style._renderer(fig)).y1
    p = b.get_position()
    name = fig.text((p.x0 + p.x1) / 2, top / size, r'(b) $N_{\mathrm{eff}}\,/\,N$', ha='center', va='top',
                    fontsize=TEXT_PT, color=INK)
    name.set_in_layout(False)
    export(fig, 'fig6_qasper_and_neff')


def fig7():
    """Speed vs. peak allocated VRAM Pareto frontier on A100 80 GB (MuSiQue 4x, eff. batch 8)."""
    legend_items = [
        ('Full (grad accum)', COLOR['exact'], 'line'),
        ('Checkpoint, m=64', GREY_500, ('k', None)),
        ('Grad PPS, 1×16', tone('blue', 300), ('k', 16)),
        ('Grad PPS, 2×8', COLOR['pps'], ('k', 16)),
        ('Grad PPS, k=8', COLOR['pps'], ('k', 8)),
    ]
    fig, axes = canvas(cols=2, panel_height=1.75, side=0, title='Speed and peak VRAM on A100 80 GB (MuSiQue 4×)',
                       legend=legend_items, quantity='Peak allocated VRAM (GB)', xlabel='Step time (ms)')
    a, b = axes[0]
    fig._style['quantities'][1].set_text('Peak allocated VRAM (GB)')

    for ax, d, tag, xticks, xlim, yticks, ylim in [
        (a, PARETO_77M, '(a) FLAN-T5-small (77M)', [400, 600, 800, 1000], (340, 1120), [0, 20, 40, 60, 80], (0, 88)),
        (b, PARETO_248M, '(b) FLAN-T5-base (248M)', [1000, 1500, 2000, 2500, 3000], (1050, 3100), [0, 20, 40, 60], (0, 66)),
    ]:
        xs, ys = zip(*d['accum'])
        ax.plot(xs, ys, color=COLOR['exact'], linewidth=1.4, zorder=3, marker='o', markersize=3.6,
                markerfacecolor=COLOR['exact'], markeredgecolor=COLOR['exact'])
        ax.plot(*d['checkpoint'], linestyle='none', zorder=4, **mark(None, GREY_500, 4.4))
        ax.plot(*d['pps_1x16'], linestyle='none', zorder=4, **mark(16, tone('blue', 300), 4.6))
        ax.plot(*d['pps_2x8'], linestyle='none', zorder=5, **mark(16, COLOR['pps'], 5.0))
        if 'pps_k8' in d:
            ax.plot(*d['pps_k8'], linestyle='none', zorder=5, **mark(8, COLOR['pps'], 4.6))
        ax.set_xticks(xticks)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        y_values(ax, yticks)
        room(ax)
        panel_label(ax, tag)
    export(fig, 'fig7_pareto_frontier')


def fig8():
    """Decisive 7-way Top-K causal ablation (3 paired seeds) paired with norm-ratio trajectory."""
    fig, axes = canvas(cols=2, panel_height=1.75, side=0, ticks='left',
                       title='Top-K ablation and gradient norm ratio (MuSiQue 1×, k=4)',
                       xlabel='(a) Validation F1 (3 seeds)', extra=(-0.02, 0, 0, 0))
    a, b = axes[0]
    b.set_xlabel('(b) Training step')

    # Panel (a): horizontal bars + individual seed dots
    y_pos = list(range(len(TOPK_ABLATION)))
    bar_colors = [COLOR[m] for _, m, _, _ in TOPK_ABLATION]
    means = [mean for _, _, mean, _ in TOPK_ABLATION]
    a.barh(y_pos, means, height=0.62, color=bar_colors, zorder=3)
    for i, (_, _, _, seeds) in enumerate(TOPK_ABLATION):
        a.plot(seeds, [i] * len(seeds), linestyle='none', marker='o', markersize=2.6,
               markerfacecolor='white', markeredgecolor=INK, markeredgewidth=0.8, zorder=5)
    a.set_yticks(y_pos, [name for name, _, _, _ in TOPK_ABLATION])
    a.set_ylim(len(TOPK_ABLATION) - 0.5, -0.5)
    a.set_xticks([0, 10, 20, 30])
    a.set_xlim(0, 32)
    a.grid(axis='y', visible=False)
    a.tick_params(length=0)
    a.tick_params(axis='y', labelsize=TEXT_PT, labelcolor=INK, pad=4)

    # Panel (b): distractor-to-support gradient norm ratio
    for m, k, lbl in (('exact', None, 'Full'), ('pps', 4, 'Gradient PPS, k=4'), ('top', 4, 'Biased Top-4')):
        b.plot(AUTOPSY_STEPS, AUTOPSY[m]['ratio'], color=COLOR[m], zorder=3, label=lbl, **mark(k, COLOR[m], 3.2))
    b.set_xticks([0, 64, 128, 192, 256])
    b.set_xlim(0, 256)
    b.set_ylim(1.0, 2.5)
    b.set_yticks([1.0, 1.5, 2.0, 2.5])
    b.set_yticklabels(['1.0', '1.5', '2.0', '2.5'])
    b.tick_params(axis='y', labelsize=TICK_PT, labelcolor=GREY_700, pad=3, length=0)
    b.set_ylabel('Distractor / support grad norm', fontsize=TEXT_PT, color=INK, labelpad=4)
    b.legend(frameon=False, fontsize=TICK_PT, loc='upper right', handlelength=1.4, borderpad=0.2, labelspacing=0.25)
    room(b)
    export(fig, 'fig8_topk_ablation')


if __name__ == '__main__':
    apply_style()
    style.plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'read-everything'})
    for draw in (fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        draw()
