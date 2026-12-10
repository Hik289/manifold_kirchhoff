"""Shared plotting style for all data figures (Times/STIX).

Every figure is saved at its exact print size (FULL = 6.75 in or COL = 3.25 in wide) and included in the paper at
scale 1, so the type prints at the sizes set here: 7 pt ticks, 8 pt axis labels and panel titles, 7 pt legends.
Use save(fig, name, legend=...) instead of savefig: it lays the axes out so that all their labels fit inside the
figure, with the figure legend, if any, in a band at the top.
Figures are written to figures/output (KIRCH_FIGURES to change it)."""
import os
import matplotlib as mpl

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)
OUT = os.environ.get('KIRCH_FIGURES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))

# one name per method: NAME in legends, SHORT in table headers and tight panels
NAME = {
    'adam': 'Adam',
    'adam_clamp': 'Adam + clamping',
    'adam_bt': 'Adam + backtracking',
    'logadam': 'Adam on log-weights',
    'lbfgs': 'L-BFGS',
    'newton': 'damped Newton',
    'kadam_s': 'VariogramAdam, full metric',
    'kadam_d': 'VariogramAdam (ours)',
    'ours_ng': 'VariogramAdam-N (ours)',
}
SHORT = {
    'adam': 'Adam', 'adam_clamp': 'Adam+clamp', 'adam_bt': 'Adam+bt', 'logadam': 'log-Adam', 'lbfgs': 'L-BFGS',
    'newton': 'Newton', 'kadam_s': 'full metric', 'kadam_d': 'VariogramAdam', 'ours_ng': 'VariogramAdam-N',
}
# colour-vision safe: every pair of method colours stays >= 9.9 apart (CIEDE2000) under simulated deuteranopia,
# protanopia and tritanopia (Machado et al. matrices)
COLOR = {
    'kadam_d': '#0b8a3c', 'kadam_s': '#7fc99a', 'ours_ng': '#0d5c63',
    'adam': '#cc79a7', 'adam_bt': '#7a7a7a', 'logadam': '#2f6fd0', 'adam_clamp': '#e09f3e',
    'lbfgs': '#1a1a1a', 'newton': '#1a1a1a',
}
MARK = {'adam': 'v', 'adam_clamp': 's', 'adam_bt': 'D', 'logadam': '^', 'lbfgs': 'P', 'newton': 'X',
        'kadam_s': 'p', 'kadam_d': 'o', 'ours_ng': '*'}
LS = {'ours_ng': (0, (4, 1.5)), 'lbfgs': (0, (5, 1.5, 1, 1.5)), 'newton': (0, (1, 1.2))}   # others solid
LW = {'kadam_d': 1.5, 'ours_ng': 1.5, 'kadam_s': 1.2, 'lbfgs': 0.85, 'newton': 0.85}         # baselines 0.9
OURS = ('kadam_d', 'ours_ng', 'kadam_s')
# legend order everywhere: first-order baselines, references, ours
ORDER = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'lbfgs', 'newton', 'kadam_s', 'kadam_d', 'ours_ng']

FAILRED = '#be232d'      # \failval red of the tables
FAILBAND = '#f6e3e3'     # background of "left the cone" bands
NAVY = '#0a0d2c'         # planted model / truth markers
GREY = '#666666'


def ls(m):
    return LS.get(m, '-')


def lw(m):
    return LW.get(m, 0.9)


def line_kw(m, label=True):
    """Keyword arguments of the training-curve line of method m."""
    kw = dict(color=COLOR[m], lw=lw(m), ls=ls(m), zorder=5 if m in OURS else 3)
    if label:
        kw['label'] = NAME[m]
    return kw


def marker_kw(m):
    """Keyword arguments of a line with markers (sweeps over step sizes): ours filled, baselines hollow."""
    ours = m in OURS
    return dict(color=COLOR[m], lw=lw(m), ls=ls(m) if m != 'ours_ng' else '-', marker=MARK[m],
                ms=(5.5 if m == 'ours_ng' else 3.4) if ours else 3.0, mfc=COLOR[m] if ours else 'white', mew=0.8,
                zorder=6 if ours else 3)


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 2.0, 'axes.titlepad': 3.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.columnspacing': 1.1,
        'legend.handletextpad': 0.5, 'legend.borderaxespad': 0.2,
        'savefig.bbox': None, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
        'axes.unicode_minus': True,
    })


def panel_label(ax, letter, text='', **kw):
    """Panel title '(a) text', left aligned, 8 pt; the only way to title a panel."""
    t = r'$\bf{(' + letter + r')}$' + ((' ' + text) if text else '')
    return ax.set_title(t, loc='left', fontsize=8, pad=kw.pop('pad', 3), **kw)


def legend_handles(methods, markers=False):
    from matplotlib.lines import Line2D
    hs = []
    for m in [m for m in ORDER if m in methods]:
        if markers:
            kw = marker_kw(m); kw['ls'] = ls(m)
        else:
            kw = line_kw(m, label=False)
        kw.pop('zorder', None)
        hs.append(Line2D([], [], label=NAME[m], **kw))
    return hs


def fail_handle(label=r'left $\mathcal{K}$'):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=GREY, marker='x', ls='none', ms=3.6, mew=1.0, label=label)


def _content_bbox(fig, renderer, skip=()):
    """Union of the tight bounding boxes (in inches) of all visible axes and figure texts, except those in skip."""
    from matplotlib.transforms import Bbox
    boxes = []
    for a in fig.axes:
        if a.get_visible():
            b = a.get_tightbbox(renderer)
            if b is not None and b.width > 0:
                boxes.append(b)
    for t in fig.texts:
        if t.get_visible() and t not in skip and t.get_text():
            boxes.append(t.get_window_extent(renderer))
    bb = Bbox.union(boxes)
    return Bbox.from_extents(*(bb.extents / fig.dpi))


LAYOUT_DPI = 200     # resolution at which save() measures text (that of the macOS backend on a high-resolution display)


def save(fig, name, legend=None, pad=0.02, gap=0.05, png_dpi=220, iters=6):
    """Fit the axes into the exact figure size and save <OUT>/<name>.pdf and .png.

    The subplot parameters (left, right, bottom, top) are solved so that the labels of all axes end `pad` inches
    inside the figure edges; a figure legend (from fig.legend) is put in a band at the top, `gap` inches above the
    highest axes decoration. Works for figures whose axes come from gridspecs that use the figure's subplot
    parameters (plt.subplots, fig.add_gridspec without left/right/top/bottom)."""
    W, H = fig.get_size_inches()
    fig.set_dpi(LAYOUT_DPI)     # measure the text at a fixed resolution: the layout is the same on every backend
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    leg_h = 0.0
    if legend is not None:
        legend.set_bbox_to_anchor((0.5, 1 - pad / H), transform=fig.transFigure)
        legend._loc = 9     # upper center
        fig.canvas.draw()
        lb = legend.get_window_extent(r)
        leg_h = lb.height / fig.dpi
    sp = fig.subplotpars
    for _ in range(iters):
        fig.canvas.draw()
        bb = _content_bbox(fig, r)
        old = dict(left=sp.left, right=sp.right, bottom=sp.bottom, top=sp.top)
        dl = old['left'] * W - bb.x0            # decoration widths outside the gridspec box (inches)
        dr = bb.x1 - old['right'] * W
        db = old['bottom'] * H - bb.y0
        dt = bb.y1 - old['top'] * H
        top_avail = H - pad - (leg_h + gap if legend is not None else 0.0)
        new = dict(left=(pad + dl) / W, right=(W - pad - dr) / W, bottom=(pad + db) / H, top=(top_avail - dt) / H)
        fig.subplots_adjust(**new)
        if max(abs(new[k] - old[k]) for k in new) < 2e-4:
            break
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=png_dpi)
    return fig
