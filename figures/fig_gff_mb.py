"""Figure 4 (main text, fig:gff): Gaussian free fields of 16x16 image patches (r = 3) trained with minibatch gradients
(4000 patches per step, five steps per epoch, 2000 epochs, cosine schedule).

(a) Median edge weight w_e of the fit of VariogramAdam-N on SVHN (its Fisher-scoring step size eta = 2), by the offset
    between the two pixels, with the rounded value printed in each cell. This run reaches the maximum-likelihood (ML)
    fit: its offset medians agree with those of the ML fit mapped in the appendix (fig_gff.py, the exact-gradient
    VariogramAdam-N run of results_lib.load_gff) to ML_RTOL relative (checked). The minibatch VariogramAdam runs stop
    short of it after 2000 epochs (at the selected eta = 10 the training NLL is 0.099 higher and 6 of the 14 offset
    medians have the other sign), so they are not mapped. Conventions of fig_gff.py: image orientation (dy = yi - yj > 0
    is up, dx > 0 is right, drawn with origin='lower'), colour map RdBu with each sign spanning its own full colour
    range (TwoSlopeNorm), colour-bar ticks from MaxNLocator on each side of zero, values in units of UNIT so that a
    cell holds at most two digits (UNIT = 10 here, and the colour-bar label says so), reference pixel in black.
(b), (c) Excess test NLL after 2000 epochs: final test NLL minus the lowest final test NLL of all runs on the same
    problem, against the step size, on SVHN and CIFAR-10. Values below FLOOR are drawn on the dashed line.
    VariogramAdam-N runs only at its Fisher-scoring step size eta = 2 (star).
    The strip above each panel marks the failed runs, whose loss became non-finite, with the geometry and glyphs of
    the strips of Figure 3 (fig_stepsize.py): one row per method that fails in (b) or (c), top to bottom in legend
    order, glyphs in the method colours, the method markers left of strip (b) name the rows, and 'failed' is written
    in strip (b). The glyph says how the run failed:
      x  left K: Adam and Adam + clamping work on the raw weights, and the loss is non-finite exactly when the
         Cholesky test of L(w) + P fails (run_gmrf.py, nll), i.e. when the iterate is no longer in K;
      +  diverged: Adam on log-weights keeps w = exp(theta) > 0, so it cannot leave K; its runs at eta = 10 (and at
         eta = 3 on CIFAR-10) blew up.
    'failed' sits at the vertical centre of the strip, as in Figure 3, unless a glyph comes within FAILED_GAP of it;
    then it is centred on the rows below the top row (in (b) Adam, the top row, has a cross at every step size).
(d) Test NLL during training on SVHN, every method at its selected step size (lowest final training NLL; a method
    that failed at every step size is shown at its smallest one, with its failure glyph where it failed).
(e) Inpainting of the central 8x8 block of the first two test patches by the conditional means of the field learned
    with w >= 0 and of the field learned by VariogramAdam (selected step sizes), and the truth, with the headers and
    the yellow outline of the block of fig_gff.py; under each prediction, the squared error of the block relative to
    the energy of the true block. The w >= 0 field is the better of Adam + clamping and Adam on log-weights by final
    training NLL (W_POS; on SVHN the two end at the same fit). fig_gff.py also shows the observed patch (block filled
    in yellow); here that column is left out (E_OBSERVED): it repeats the truth outside the outlined block, and
    without it the thumbnails are 0.45 instead of 0.37 in wide and the panel titles keep their distance (a fourth
    column needs 0.3 in more width, because the header 'VariogramAdam' is 0.62 in long).

Curves that coincide stay visible, as in fig_stepsize.py and fig_teacher.py: Adam is dashed and drawn above Adam +
backtracking (wherever Adam stays in K the two runs are identical, to 1e-14), and Adam on log-weights is drawn above
Adam + clamping (both reach the best fit with w >= 0).

Reads the runs of final_minibatch (results/minibatch, read through runstore.py) through minibatch_lib, and for the check of (a) the ML fit of
fig_gff.py through results_lib.load_gff. Missing problems, methods or runs are skipped and a panel without data says
so. Prints layout checks and the facts for the caption. The panel functions are shared with the appendix figure
(fig_minibatch.py)."""
import json, math, re, collections, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')                   # the layout depends on text extents: the same renderer everywhere
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox, blended_transform_factory, offset_copy
from mpl_toolkits.axes_grid1 import make_axes_locatable
import style
from style import FULL, NAME, SHORT, COLOR
import minibatch_lib as M
import runstore as RS

style.setup()

METHODS = M.METHODS                       # adam, adam_clamp, adam_bt, logadam, kadam_d, ours_ng
LRS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]    # step-size grid of every method except VariogramAdam-N
NG_LR = 2.0                               # VariogramAdam-N: Fisher-scoring step size
EXPECTED = {m: (1 if m == 'ours_ng' else len(LRS)) for m in METHODS}
DSN = {'cifar10': 'CIFAR-10', 'svhn': 'SVHN', 'fmnist': 'Fashion-MNIST'}
FLOOR = 1e-4                              # excess test NLL below this is drawn on the dashed floor line
XLIM = (0.02, 15)
STRIP_H, STRIP_PAD = 0.19, 0.025          # failure strip height and gap above the sweep axes (in), as fig_stepsize.py
ADAM_LS = (0, (2.6, 1.5))                 # dashed Adam, as in fig_stepsize.py and fig_teacher.py
# drawing order of the baselines (added to the z-order of style): backtracking, clamping, log-weights, Adam on top
ZORDER = {'adam_bt': 0.0, 'adam_clamp': 0.1, 'logadam': 0.2, 'adam': 0.5}
FLOOR_KW = dict(color=style.GREY, lw=0.6, ls=(0, (3, 2)), zorder=1.5)
# failure glyphs, as fig_stepsize.py (see the docstring): x = left K (raw weights), + = diverged (log-weights stay
# positive); the + is drawn larger so that its arms are about as long as those of the x. A method that fails and has
# no glyph here stops the script.
FAIL_MARK = {'adam': 'x', 'adam_clamp': 'x', 'logadam': '+'}
FAIL_LABEL = {'x': r'left $\mathcal{K}$', '+': 'diverged'}
FAIL_KW = {'x': dict(ms=3.0, mew=1.0), '+': dict(ms=3.7, mew=1.0)}
CURVE_FAIL_SCALE = 1.2                    # failure glyph at the end of a training curve: 20% larger than in the strip
ROWLAB_DX, ROWLAB_MS = 4.0, 2.7           # method markers naming the strip rows: offset of their centre left of the
                                          # strip and size (pt), as fig_stepsize.py
FAILED_GAP = 1.5                          # least distance (pt) between the word 'failed' and a glyph of its strip
NUMFS = 6.5                               # in-plot numbers: cell values, block errors, notes
MINUS = '−'                               # true minus sign of the cell values (text mode, narrower than math mode)
MAP = 'ours_ng'                           # the fit mapped in (a): VariogramAdam-N, which reaches the ML fit
ML_KEY = ('svhn', 16, 3.0)                # its ML fit in results_lib.load_gff (as fig_gff.py, GFF_DS=svhn)
ML_RTOL = 1e-3                            # largest relative difference of an offset median from the ML fit
W_POS = ('adam_clamp', 'logadam')         # (e): the w >= 0 field is the better of these by final training NLL
YELLOW = '#f2c14e'                        # the missing block: filled in the observed patch, outlined elsewhere
H = 1.80                                  # figure height (in)
# (e): bands of the thumbnail grid (in): column headers, block errors under a row, gap between the rows, bottom pad;
# least gap between two column headers and between two thumbnails
E_HEAD, E_ERR, E_GY, E_BOT = 0.14, 0.10, 0.03, 0.02
E_HGAP, E_GXMIN = 0.045, 0.05
E_OBSERVED = False                        # (e) without the observed patch (see the docstring)
# columns of the figure (widths in inches, up to the common scale set by style.save): (a) with its colour bar |
# colour-bar labels and the y labels of (b) | (b) | gap | (c) | y labels of (d) | (d) | gap | (e)
WIDTHS = [1.08, 0.93, 0.645, 0.067, 0.645, 0.46, 1.0, 0.10, 1.45]


def num(v, fmt):
    """Number in math mode (true minus sign)."""
    return r'$' + (fmt % v) + r'$'


def cellnum(v):
    """Integer in text mode with a true minus sign, as the cell values of fig_gff.py."""
    return ('%d' % v).replace('-', MINUS)


def method_kw(m, markers):
    """Line (and marker) style of method m: style.marker_kw / style.line_kw, Adam dashed and on top of the baselines."""
    kw = style.marker_kw(m) if markers else style.line_kw(m, label=False)
    kw['zorder'] += ZORDER.get(m, 0)
    if m == 'adam':
        kw['ls'] = ADAM_LS
    return kw


def legend(fig, methods, glyphs=('x',), ncol=4):
    """Figure legend in style.ORDER, Adam dashed, then the failure glyphs that appear in the figure (x left K,
    + diverged), as fig_stepsize.py. ncol = 4: two rows, filled column by column as in fig_teacher.py, so that the
    columns pair Adam / clamping, backtracking / log-weights, the two VariogramAdams, and the two failure glyphs."""
    hs = style.legend_handles(methods, markers=True)
    for h in hs:
        if h.get_label() == NAME['adam']:
            h.set_linestyle(ADAM_LS)
    for mk in [g for g in ('x', '+') if g in set(glyphs)]:
        h = style.fail_handle(label=FAIL_LABEL[mk])
        h.set_marker(mk)
        h.set_markersize(h.get_markersize() * FAIL_KW[mk]['ms'] / FAIL_KW['x']['ms'])
        hs.append(h)
    return fig.legend(handles=hs, loc='upper center', ncol=min(ncol, len(hs)))


def note(ax, text, y=0.5, va='center'):
    """Grey note inside a panel (missing data)."""
    ax.text(0.5, y, text, transform=ax.transAxes, ha='center', va=va, fontsize=NUMFS, color=style.GREY,
            linespacing=1.15, zorder=10)


def pending(runs, key):
    """SHORT names of the methods whose runs on this problem are not all in yet."""
    rows = runs.get(key, {})
    return [SHORT[m] for m in METHODS if len(rows.get(m, {})) < EXPECTED[m]]


def n_pending(runs, key):
    """Number of runs on this problem that are not in yet (six step sizes per method, one for VariogramAdam-N)."""
    rows = runs.get(key, {})
    return sum(max(EXPECTED[m] - len(rows.get(m, {})), 0) for m in METHODS)


def nice_yticks(ax, lo, hi, fmt='%g'):
    """Linear y ticks from MaxNLocator (steps 1, 2, 2.5, 5), with at least three inside [lo, hi]."""
    for nb in (4, 5, 6, 8):
        loc = MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10])
        ticks = [t for t in loc.tick_values(lo, hi) if lo <= t <= hi]
        if len(ticks) >= 3:
            break
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: num(v, fmt)))
    return ticks


# --------------------------------------------------------------------------------------------- step-size sweeps
def excess(runs, key):
    """Reference (lowest final test NLL of all finite runs; None if there is none) and
    {method: (step sizes, ok, excess test NLL)}."""
    rows = runs.get(key, {})
    fin = [r['test'] for m in METHODS for r in rows.get(m, {}).values() if not r['failed']]
    ref = min(fin) if fin else None
    out = {}
    for m in METHODS:
        bylr = rows.get(m, {})
        if bylr:
            lrs = np.array(sorted(bylr))
            ok = np.array([not bylr[l]['failed'] for l in lrs])
            ex = np.array([bylr[l]['test'] - ref if ref is not None and not bylr[l]['failed'] else np.nan
                           for l in lrs])
            out[m] = (lrs, ok, ex)
    return ref, out


def failers_of(runs, keys):
    """Methods that fail anywhere on these problems, in style.ORDER: one band row each."""
    return [m for m in style.ORDER if m in METHODS and
            any(r['failed'] for key in keys for r in runs.get(key, {}).get(m, {}).values())]


def sweep_ylim(runs, keys):
    """Common y-limits of the sweep panels: from just below the floor to above the largest finite excess."""
    top = 0.0
    for key in keys:
        _, ex = excess(runs, key)
        for lrs, ok, e in ex.values():
            if ok.any():
                top = max(top, np.nanmax(e))
    hi = max(1e3, 10 ** math.ceil(math.log10(max(top, 1e-12)) + 0.35))
    return 4e-5, hi


def strip_labels(st, failers):
    """Label the first strip as fig_stepsize.py does: 'failed' inside the strip, and each failing method's own (hollow)
    marker just left of the strip, naming its row. Returns the word (place_failed moves it off the glyphs)."""
    row = {m: len(failers) - 1 - k for k, m in enumerate(failers)}
    word = st.text(0.025, 0.5, 'failed', transform=st.transAxes, fontsize=7, color=style.FAILRED, ha='left',
                   va='center')
    tr = offset_copy(blended_transform_factory(st.transAxes, st.transData), fig=st.figure, x=-ROWLAB_DX,
                     units='points')
    for m in failers:
        kw = style.marker_kw(m)
        st.plot([0], [row[m]], transform=tr, clip_on=False, ls='none', marker=kw['marker'], ms=ROWLAB_MS,
                color=kw['color'], mfc=kw['mfc'], mew=0.75)
    return word


def glyph_clearance(fig, st, word):
    """Least distance (pt) between the box of the word and the glyphs (failure glyphs and row labels) of strip st."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = word.get_window_extent(r)
    best = math.inf
    for ln in st.lines:
        x, y = ln.get_data()
        pts = ln.get_transform().transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
        h = (ln.get_markersize() + ln.get_markeredgewidth()) / 2 * fig.dpi / 72      # half side of the glyph (px)
        for px, py in pts:
            dx = max(bb.x0 - (px + h), (px - h) - bb.x1, 0.0)
            dy = max(bb.y0 - (py + h), (py - h) - bb.y1, 0.0)
            best = min(best, math.hypot(dx, dy) * 72 / fig.dpi)
    return best


def place_failed(fig, st, word, n_rows):
    """After the layout: keep 'failed' at the vertical centre of the strip, as fig_stepsize.py, unless a glyph comes
    within FAILED_GAP points of it; then centre its letters on the rows below the top row. Returns the clearance (pt)
    and where the word is ('centre' or 'lower rows'); the caller saves the figure again."""
    c = glyph_clearance(fig, st, word)
    if c >= FAILED_GAP or n_rows < 2:
        return c, 'centre'
    word.set_transform(blended_transform_factory(st.transAxes, st.transData))
    word.set_position((0.025, (n_rows - 2) / 2))          # rows are at 0, ..., n_rows - 1 (top)
    word.set_verticalalignment('center_baseline')         # letters (no descenders) centred on that height
    return glyph_clearance(fig, st, word), 'lower rows'


def sweep_panel(ax, st, runs, key, failers, ylim, first, strip_label=True, glyphs=None):
    """Excess test NLL against the step size on one problem, and the strip of the failed runs above it.
    glyphs: a set that collects the failure glyphs drawn (for the legend).
    Returns the reference, the excess test NLL by method and the word 'failed' (None unless first)."""
    ref, ex = excess(runs, key)
    row = {m: len(failers) - 1 - k for k, m in enumerate(failers)}
    for m in METHODS:
        if m not in ex:
            continue
        lrs, ok, e = ex[m]
        y = np.where(ok, np.maximum(np.nan_to_num(e, nan=FLOOR), FLOOR), np.nan)
        kw = method_kw(m, markers=True)
        if m == 'ours_ng':
            kw['ls'] = 'none'
        ax.plot(lrs, y, **kw)
        if (~ok).any():
            mk = FAIL_MARK[m]                       # KeyError: a method that fails needs a glyph (see FAIL_MARK)
            st.plot(lrs[~ok], np.full((~ok).sum(), row[m]), ls='none', marker=mk, color=COLOR[m], zorder=3,
                    **FAIL_KW[mk])
            if glyphs is not None:
                glyphs.add(mk)
    ax.axhline(FLOOR, **FLOOR_KW)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(*XLIM); ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
    ax.xaxis.set_minor_locator(FixedLocator([0.03, 0.3, 3])); ax.xaxis.set_minor_formatter(NullFormatter())
    k0 = int(round(math.log10(FLOOR)))
    exps = range(k0, int(round(math.log10(ylim[1]))) + 1)
    ax.yaxis.set_major_locator(FixedLocator([10.0 ** k for k in exps if (k - k0) % 2 == 0]))
    ax.yaxis.set_minor_locator(FixedLocator([10.0 ** k for k in exps if (k - k0) % 2 != 0]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    # set on every panel: set_yscale of a panel that shares y resets the formatter of all of them
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, p: (r'$\leq\!10^{%d}$' if round(math.log10(v)) == k0 else r'$10^{%d}$') % round(math.log10(v))))
    ax.set_xlabel(r'step size $\eta$')
    if first:
        ax.set_ylabel('excess test NLL')
    else:
        ax.tick_params(labelleft=False)
    # strip of the failed runs: one row per failing method, glyphs in the method colours
    st.set_facecolor(style.FAILBAND)
    st.grid(False)
    for s in st.spines.values():
        s.set_visible(False)
    st.set_ylim(-0.5, max(len(failers), 1) - 0.5)
    st.set_yticks([])
    st.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    word = strip_labels(st, failers) if first and strip_label and failers else None
    if ref is None:
        note(ax, 'runs pending' if not ex else 'every run failed')
    else:
        n = n_pending(runs, key)
        if n:
            note(ax, '%d run%s pending' % (n, 's' if n > 1 else ''), y=0.97, va='top')
    return ref, ex, word


# --------------------------------------------------------------------------------------------- training curves
def test_curve(r):
    """Epochs and test NLL of the finite points of the training curve of run record r."""
    ep = np.array([q['epoch'] for q in r['curve']], float)
    te = np.array([q['test'] if q.get('test') is not None else np.nan for q in r['curve']], float)
    good = np.isfinite(te)
    return ep[good], te[good]


def curve_range(best, key):
    """Data range of the y-limits of curve_panel: (lowest value of any curve, highest value at epoch 1); None if no
    curve has a finite point."""
    lo, hi = math.inf, -math.inf
    for m in METHODS:
        r = best.get(key, {}).get(m)
        if r is not None and r['curve']:
            _, te = test_curve(r)
            if te.size:
                lo, hi = min(lo, te.min()), max(hi, te[0])
    return (lo, hi) if lo < math.inf else None


def curve_panel(ax, best, key, first=True, ylabel='test NLL (nats / pixel)', glyphs=None, yrange=None):
    """Test NLL during training of every method at its selected step size. Robust y-limits: from the lowest value of
    any curve to the highest first point of a curve (the end of epoch 1; every run starts from the same uniform
    weights), with 6% margins (yrange: that data range, if given, e.g. over several panels that share the y axis); a
    later excursion above it (a spike of Adam + backtracking, a run before it fails) would be clipped at the top of
    the axes, and clipped() counts such points. A run that failed ends in its failure glyph.
    Returns the methods drawn and the y-limits (None without data)."""
    b = best.get(key, {})
    drawn = []
    for m in METHODS:
        r = b.get(m)
        if r is None or not r['curve']:
            continue
        ep, te = test_curve(r)
        if not te.size:
            continue
        ax.plot(ep, te, **method_kw(m, markers=False))
        if r['failed']:
            mk = FAIL_MARK[m]
            kw = {k: v * (CURVE_FAIL_SCALE if k == 'ms' else 1) for k, v in FAIL_KW[mk].items()}
            ax.plot(ep[-1], te[-1], ls='none', marker=mk, color=COLOR[m], zorder=7, clip_on=False, **kw)
            if glyphs is not None:
                glyphs.add(mk)
        drawn.append(m)
    ax.set_xscale('log'); ax.set_xlim(1, 2000)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('epoch')
    if ylabel and first:
        ax.set_ylabel(ylabel)
    if not drawn:
        ax.set_yticks([])
        note(ax, 'runs pending')
        return drawn, None
    lo, hi = yrange or curve_range(best, key)
    pad = 0.06 * (hi - lo) if hi > lo else 0.05
    ax.set_ylim(lo - pad, hi + pad)
    nice_yticks(ax, lo - pad, hi + pad)
    return drawn, (lo - pad, hi + pad)


def clipped(ax):
    """Points of the curves (and failure glyphs) of ax outside its y-limits: {colour: count}; empty if none."""
    lo, hi = ax.get_ylim()
    out = collections.Counter()
    for ln in ax.lines:
        y = np.asarray(ln.get_ydata(), float)
        n = int(((y < lo) | (y > hi)).sum())
        if n:
            out[matplotlib.colors.to_hex(ln.get_color())] += n
    return dict(out)


# --------------------------------------------------------------------------------------------- (a) and (e)
def offset_medians(d, R=3):
    """Median edge weight by pixel offset (dy up, dx right) of the run record d, on the (2R+1) x (2R+1) grid; as
    fig_gff.py: row dy + R, column dx + R, drawn with origin='lower'."""
    w = np.array(d['w_final']); E = np.array(d['edges']); k = d['patch']
    acc = collections.defaultdict(list)
    for (i, j), we in zip(E, w):
        yi, xi = divmod(int(i), k); yj, xj = divmod(int(j), k)
        dy, dx = yi - yj, xj - xi           # image orientation: dy > 0 is up (pixel rows are numbered downwards)
        acc[(dy, dx)].append(we); acc[(-dy, -dx)].append(we)
    S = np.full((2 * R + 1, 2 * R + 1), np.nan)
    for (dy, dx), v in acc.items():
        if abs(dy) <= R and abs(dx) <= R:
            S[dy + R, dx + R] = np.median(v)
    return S, w


def weight_panel(fig, ax, d, R=3):
    """Median edge weight by pixel offset, as (a) of fig_gff.py. Returns the medians (in w_e), the weights, the unit
    of the printed values, the colour-bar axes and the cell texts."""
    S_raw, w = offset_medians(d, R)
    unit = 10.0 ** max(0, int(np.floor(np.log10(np.nanmax(np.abs(S_raw))))) - 1)    # cells hold at most two digits
    S = S_raw / unit
    lo, hi = min(np.nanmin(S), -1e-9), max(np.nanmax(S), 1e-9)
    norm = TwoSlopeNorm(0.0, lo, hi)          # each sign spans its own full colour range
    cmap = plt.get_cmap('RdBu')
    im = ax.imshow(S, cmap=cmap, norm=norm, origin='lower', interpolation='nearest')
    ax.grid(False)
    cells = []
    for (r_, c_), v in np.ndenumerate(S):
        if np.isfinite(v):
            rgb = cmap(norm(v))
            dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
            cells.append(ax.text(c_, r_, cellnum(round(v)), ha='center', va='center', fontsize=NUMFS,
                                 color='white' if dark else 'black'))
    ax.add_patch(Rectangle((R - 0.32, R - 0.32), 0.64, 0.64, color='black', lw=0))      # the reference pixel
    ticks = [0, R, 2 * R]
    labels = [r'$-%d$' % R, r'$0$', r'$%d$' % R]
    ax.set_xticks(ticks); ax.set_xticklabels(labels)
    ax.set_yticks(ticks); ax.set_yticklabels(labels)
    ax.set_xlabel(r'offset $\Delta x$'); ax.set_ylabel(r'offset $\Delta y$')
    div = make_axes_locatable(ax)
    div.set_anchor('N')                      # top of the map level with the tops of the other panels
    cax = div.append_axes('right', size=0.065, pad=0.05)
    cax.grid(False)
    cb = fig.colorbar(im, cax=cax)
    loc = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    cb.set_ticks(sorted(set(t for t in list(loc.tick_values(lo, 0)) + list(loc.tick_values(0, hi))
                            if lo <= t <= hi)))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: num(v, '%g')))
    cb.ax.tick_params(length=2, pad=1.2)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5)
    cb.set_label(r'median $w_e$' + ('' if unit == 1 else r'$\,/\,%g$' % unit), labelpad=2)
    return S_raw, w, unit, cax, cells


def block_mask(k):
    q = k // 4
    blk = np.zeros((k, k), bool); blk[q:k - q, q:k - q] = True
    return blk


def block_err(true, pred, blk):
    """squared error over the central block relative to the energy of the true block"""
    return ((pred[blk] - true[blk]) ** 2).sum() / (true[blk] ** 2).sum()


def thumb_box(fig, frame, i, j, n_ex, n_col, geom):
    """Locator (figure fraction) of the thumbnail of example i in column j: n_ex rows from the top of the empty axes
    frame (below a band for the column headers) down to the bottom of the figure, n_col columns across its width.
    The side is the largest that fits the height, the width with gaps of at least E_GXMIN, and the column headers
    (centres at least geom['pitch'] apart); spare height goes to the gap between the rows."""
    def locate(ax, renderer):
        W_, H_ = fig.get_size_inches()
        f = frame.get_position()
        top, x0, wd = f.y1 * H_, f.x0 * W_, f.width * W_
        avail = top - E_HEAD - n_ex * E_ERR - (n_ex - 1) * E_GY - E_BOT
        th = min(avail / n_ex, (wd - (n_col - 1) * E_GXMIN) / n_col, wd - (n_col - 1) * geom['pitch'])
        gx = (wd - n_col * th) / (n_col - 1)
        gy = E_GY + (avail - n_ex * th) / max(n_ex - 1, 1)
        y0 = top - E_HEAD - (i + 1) * th - i * (E_ERR + gy)
        geom.update(th=th, gx=gx, gy=gy)
        return Bbox.from_bounds((x0 + j * (th + gx)) / W_, y0 / H_, th / W_, th / H_)
    return locate


def inpaint_panel(fig, frame, true, preds, heads, n_ex=2, observed=False):
    """Thumbnails of n_ex test patches in the empty axes frame, as (c) of fig_gff.py: with observed, first the observed
    patch (missing block filled in yellow); then one column per prediction in preds and the truth (block outlined);
    the block error is printed under every prediction. heads: one header per column.
    Returns the errors [example][prediction], the thumbnail axes and the geometry."""
    gray = plt.get_cmap('gray').copy(); gray.set_bad(YELLOW)
    k = int(round(math.sqrt(len(true[0]))))
    blk = block_mask(k)
    q = k // 4
    n_col = len(preds) + 1 + int(observed)
    assert len(heads) == n_col, heads
    geom = dict(pitch=0.0)
    errs, thumbs = [], []
    for i in range(n_ex):
        t = np.array(true[i]).reshape(k, k)
        obs = t.copy(); obs[blk] = np.nan
        imgs = ([(obs, False)] if observed else []) + [(np.array(p[i]).reshape(k, k), True) for p in preds] + \
            [(t, False)]
        row = []
        for j, (img, is_pred) in enumerate(imgs):
            a = frame.inset_axes([0, 0, 1, 1])
            a.set_axes_locator(thumb_box(fig, frame, i, j, n_ex, n_col, geom))
            a.imshow(img, cmap=gray, vmin=t.min(), vmax=t.max(), interpolation='nearest')
            if j > 0 or not observed:
                a.add_patch(Rectangle((q - 0.5, q - 0.5), k - 2 * q, k - 2 * q, fill=False, ec=YELLOW, lw=0.8))
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.4)
            if i == 0:
                a.set_title(heads[j], fontsize=7, pad=2.0)
            if is_pred:
                e = block_err(t, img, blk)
                row.append(e)
                a.annotate('%.0f%%' % (100 * e), xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -1.5),
                           textcoords='offset points', ha='center', va='top', fontsize=NUMFS)
            thumbs.append(a)
        errs.append(row)
    # the least distance between the centres of two neighbouring columns at which their headers keep E_HGAP apart
    r = fig.canvas.get_renderer()
    hw = [a.title.get_window_extent(r).width / fig.dpi for a in thumbs[:n_col]]
    geom['pitch'] = max((u + v) / 2 for u, v in zip(hw, hw[1:])) + E_HGAP
    return errs, thumbs, geom


def load_json(rec):
    return RS.load(rec['file'])


def ml_deviation(S):
    """Largest relative difference between the offset medians S (in w_e) and those of the ML fit mapped by fig_gff.py
    (the exact-gradient VariogramAdam-N run of results_lib.load_gff); also returns that run's record."""
    from results_lib import load_gff
    ml = load_gff()[ML_KEY][MAP]
    S_ml, _ = offset_medians(load_json(ml))
    fin = np.isfinite(S_ml)
    assert np.array_equal(fin, np.isfinite(S))
    return float(np.max(np.abs(S[fin] - S_ml[fin]) / np.abs(S_ml[fin]))), ml


def w_pos(b):
    """(e): the w >= 0 fit, the better of W_POS by final training NLL (None unless one of them has a finite run)."""
    ok = [m for m in W_POS if m in b and not b[m]['failed']]
    return min(ok, key=lambda m: b[m]['train']) if ok else None


# --------------------------------------------------------------------------------------------- layout checks
def small_texts(fig, limit=6.5):
    """Visible texts (tick labels included) smaller than limit points."""
    out = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < limit - 1e-9:
            out.append((t.get_text(), t.get_fontsize()))
    return out


def text_boxes(fig):
    """(text, bbox in inches) of every visible non-empty text of the figure, tick labels and legend included."""
    r = fig.canvas.get_renderer()
    out = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(r)
            if bb.width > 0:
                out.append((t.get_text(), Bbox.from_extents(*(bb.extents / fig.dpi))))
    return out


def overlaps(fig, tol=0.0):
    """Pairs of texts whose boxes overlap (by more than tol inches each way)."""
    bs = text_boxes(fig)
    out = []
    for (s, a), (u, b) in itertools.combinations(bs, 2):
        if min(a.x1, b.x1) - max(a.x0, b.x0) > tol and min(a.y1, b.y1) - max(a.y0, b.y0) > tol:
            out.append((s, u))
    return out


def outside(fig, eps=1e-3):
    """Texts that reach beyond the figure edges."""
    W, Hf = fig.get_size_inches()
    return [s for s, b in text_boxes(fig) if b.x0 < -eps or b.y0 < -eps or b.x1 > W + eps or b.y1 > Hf + eps]


# --------------------------------------------------------------------------------------------- figure
def main():
    runs, best = M.load()
    key, key_c = ('svhn', 3.0), ('cifar10', 3.0)
    fig = plt.figure(figsize=(FULL, H), dpi=200)      # dpi of the layout computation (text extents) only
    gs = fig.add_gridspec(1, len(WIDTHS), width_ratios=WIDTHS, wspace=0.0)
    glyphs = set()

    # (a) median edge weight of the fit of VariogramAdam-N by pixel offset, checked against the ML fit of fig_gff.py
    ax_a = fig.add_subplot(gs[0, 0])
    rec_a = runs.get(key, {}).get(MAP, {}).get(NG_LR)
    S = cax = None
    if rec_a is not None and not rec_a['failed']:
        S, w_a, unit, cax, cells = weight_panel(fig, ax_a, load_json(rec_a))
        dev, rec_ml = ml_deviation(S)
        assert dev < ML_RTOL, dev
    else:
        ax_a.set_xticks([]); ax_a.set_yticks([]); note(ax_a, 'run pending')
    style.panel_label(ax_a, 'a', r'Fitted $w_e$, ' + DSN[key[0]])

    # (b), (c) excess test NLL against the step size, failure strips above
    failers = failers_of(runs, [key, key_c])
    ylim = sweep_ylim(runs, [key, key_c])
    sweeps, sweep_axes, strips, word = {}, [], [], None
    for col, kk, letter in ((2, key, 'b'), (4, key_c, 'c')):
        first = not sweep_axes
        ax = fig.add_subplot(gs[0, col], sharey=None if first else sweep_axes[0])
        st = make_axes_locatable(ax).append_axes('top', size=STRIP_H, pad=STRIP_PAD, sharex=ax)
        ref, ex, wd = sweep_panel(ax, st, runs, kk, failers, ylim, first=first, glyphs=glyphs)
        sweeps[kk] = (ref, ex)
        word = word or wd
        style.panel_label(st, letter, DSN[kk[0]])
        sweep_axes.append(ax); strips.append(st)

    # (d) test NLL during training on SVHN
    ax_d = fig.add_subplot(gs[0, 6])
    drawn_d, ylim_d = curve_panel(ax_d, best, key, glyphs=glyphs)
    style.panel_label(ax_d, 'd', 'Training, ' + DSN[key[0]])

    # (e) inpainting of the central block by the w >= 0 field and by VariogramAdam (selected step sizes)
    frame = fig.add_subplot(gs[0, 8]); frame.axis('off')
    style.panel_label(frame, 'e', 'Inpainting, ' + DSN[key[0]])
    b = best.get(key, {})
    pos = w_pos(b)
    errs, thumbs, geom = None, [], {}
    if pos is not None and 'kadam_d' in b and not b['kadam_d']['failed']:
        ex_p = load_json(b[pos])['inpaint_examples']
        ex_o = load_json(b['kadam_d'])['inpaint_examples']
        assert np.allclose(ex_p['true'], ex_o['true'])          # the same test patches
        heads = (['observed'] if E_OBSERVED else []) + [r'$w\geq0$', SHORT['kadam_d'], 'truth']
        errs, thumbs, geom = inpaint_panel(fig, frame, ex_o['true'], [ex_p['pred'], ex_o['pred']], heads,
                                           observed=E_OBSERVED)
    else:
        note(frame, 'runs pending')

    shown = [m for m in METHODS if any(m in ex for _, ex in sweeps.values()) or m in drawn_d]
    leg = legend(fig, shown, glyphs)
    style.save(fig, 'fig_gff_mb', legend=leg)
    if word is not None:                    # needs the final layout; the word stays inside the strip
        clear, where = place_failed(fig, strips[0], word, len(failers))
        style.save(fig, 'fig_gff_mb', legend=leg)

    # ------------------------------------------------------------------ layout checks (inches from the bottom left)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = lambda a: a.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
    tbb = lambda a: a.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())
    print('figure %.2f x %.2f in | legend %.3f x %.3f in (of %.2f in), x %.3f-%.3f' %
          (FULL, H, ext(leg).width, ext(leg).height, FULL, ext(leg).x0, ext(leg).x1))
    for name, a in (('(a)', ax_a), ('(b)', sweep_axes[0]), ('(c)', sweep_axes[-1]), ('(d)', ax_d)):
        p = ext(a)
        print('%s axes %.3f x %.3f in, x %.3f-%.3f, y %.3f-%.3f' % (name, p.width, p.height, p.x0, p.x1, p.y0, p.y1))
    if S is not None:
        cell = ext(ax_a).width / S.shape[1]
        widest = max(cells, key=lambda t: ext(t).width)
        print('(a) map cell %.3f in = %.1f pt; widest value %r: advance %.1f pt' %
              (cell, cell * 72, widest.get_text(), ext(widest).width * 72))
    sb, sa = ext(strips[0]), ext(sweep_axes[0])
    print('strip (b) %.3f in high, %.3f in above the axes' % (sb.height, sb.y0 - sa.y1))
    if word is not None:
        print("strip (b): 'failed' at the %s, %.2f pt from the nearest glyph" % (where, clear))
    if thumbs:
        n_col = len(thumbs) // 2
        heads_bb = [ext(a.title) for a in thumbs[:n_col]]
        lowest = min(ext(t).y0 for a in thumbs for t in a.texts)
        print('(e) thumbnails %.3f in, column gap %.3f in, row gap (errors to next row) %.3f in, x %.3f-%.3f | '
              'header gaps %s in | headers top %.3f in, frame top %.3f in | lowest block error %.3f in, lowest x '
              'label %.3f in' % (geom['th'], geom['gx'], geom['gy'], ext(thumbs[0]).x0, ext(thumbs[n_col - 1]).x1,
                                 ['%.3f' % (v.x0 - u.x1) for u, v in zip(heads_bb, heads_bb[1:])],
                                 max(h.y1 for h in heads_bb), ext(frame).y1, lowest,
                                 min(ext(a.xaxis.label).y0 for a in sweep_axes + [ax_d, ax_a])))
    titles = sorted([a._left_title for a in [ax_a, ax_d, frame] + strips], key=lambda t: ext(t).x0)
    print('panel titles: x0 %s | gaps %s in' % (['%.3f' % ext(t).x0 for t in titles],
                                                ['%.3f' % (ext(u).x0 - ext(t).x1) for t, u in zip(titles, titles[1:])]))
    if cax is not None:
        rowlab = min(ext(ln).x0 for ln in strips[0].lines if ln.get_transform() != strips[0].transData)
        print('ink gaps: colour bar (with labels) to the y label of (b) %.3f in, to the row labels of strip (b) %.3f '
              'in; right edge of (c) to the y tick labels of (d) %.3f in; (d) to the (e) thumbnails %.3f in' %
              (ext(sweep_axes[0].yaxis.label).x0 - tbb(cax).x1, rowlab - tbb(cax).x1,
               min(ext(t).x0 for t in ax_d.get_yticklabels() if t.get_text()) - ext(sweep_axes[-1]).x1,
               (ext(thumbs[0]).x0 if thumbs else ext(frame).x0) - ext(ax_d).x1))
    print('(d) points outside the y-limits:', clipped(ax_d) or 'none')
    print('texts below 6.5 pt:', small_texts(fig) or 'none')
    print('overlapping texts:', overlaps(fig) or 'none', '| texts outside the figure:', outside(fig) or 'none')

    # ------------------------------------------------------------------ facts for the caption
    print('\n--- facts')
    R = 3
    if S is not None:
        print('(a) SVHN r=3 VariogramAdam-N eta=%g: final training NLL %.6f, test NLL %.4f; %d edges, %.1f%% negative; '
              'unit %g; colour-bar ticks %s' % (rec_a['lr'], rec_a['train'], rec_a['test'], w_a.size,
                                                 100 * (w_a < 0).mean(), unit,
                                                 [t.get_text() for t in cax.get_yticklabels()]))
        print('    ML fit (%s): final training NLL %.6f (difference %.1e), test NLL %.4f; offset medians agree to %.2e '
              'relative (largest; tolerance %g)' % (RS.relname(rec_ml['file']), rec_ml['train'],
                                                     rec_a['train'] - rec_ml['train'], rec_ml['test'], dev, ML_RTOL))
        print('    medians (dy up, dx right; w_e): ' + ', '.join(
            '(%+d,%+d) %.2f' % (dy, dx, S[dy + R, dx + R]) for dy in range(0, R + 1) for dx in range(-R, R + 1)
            if (dy > 0 or dx > 0) and np.isfinite(S[dy + R, dx + R])))
        print('    printed cells (units of %g): ' % unit + ', '.join(
            '(%+d,%+d) %s' % (dy, dx, cellnum(round(S[dy + R, dx + R] / unit))) for dy in range(0, R + 1)
            for dx in range(-R, R + 1) if (dy > 0 or dx > 0) and np.isfinite(S[dy + R, dx + R])))
        kd = b.get('kadam_d')
        if kd is not None and not kd['failed']:
            S_k, _ = offset_medians(load_json(kd))
            half = [(dy, dx) for dy in range(0, R + 1) for dx in range(-R, R + 1) if (dy > 0 or dx > 0)
                    and np.isfinite(S[dy + R, dx + R])]
            flips = [(dy, dx) for dy, dx in half if np.sign(S_k[dy + R, dx + R]) != np.sign(S[dy + R, dx + R])]
            print('    not mapped: VariogramAdam at its selected eta=%g ends %.4f above in training NLL; %d of its %d '
                  'offset medians have the other sign: %s' % (kd['lr'], kd['train'] - rec_a['train'], len(flips),
                                                             len(half), flips))
    for kk, (ref, ex) in sweeps.items():
        if ref is None:
            continue
        rows = runs[kk]
        bestrun = min((r for m in METHODS for r in rows.get(m, {}).values() if not r['failed']), key=lambda r: r['test'])
        print('(%s) %s r=%g: reference = %s eta=%g, test NLL %.4f' % ('b' if kk == key else 'c', DSN[kk[0]], kk[1],
                                                                       bestrun['method'], bestrun['lr'], ref))
        for m, (lrs, ok, e) in ex.items():
            how = FAIL_LABEL[FAIL_MARK[m]].replace(r'$\mathcal{K}$', 'K') if (~ok).any() else '-'
            print('    %-11s failed (%s) at %-28s excess %s' % (
                m, how, [float(l) for l in lrs[~ok]], ', '.join('%g:%.2g' % (l, v) for l, v, o in zip(lrs, e, ok) if o)))
        print('    status of the failed runs:', sorted(set(re.sub(r'epoch \d+', 'epoch N', r['status'])
                                                           for m in METHODS for r in rows.get(m, {}).values()
                                                           if r['failed'])))
        print('    below the floor %g:' % FLOOR, [(m, float(l)) for m, (lrs, ok, e) in ex.items()
                                                 for l, v, o in zip(lrs, e, ok) if o and v < FLOOR])
        top = max((np.nanmax(e) for lrs, ok, e in ex.values() if ok.any()), default=float('nan'))
        print('    largest excess %.3g (y-limits %s); pending: %s' % (top, ylim, pending(runs, kk)))
        kd_ex = ex.get('kadam_d')
        if kd_ex is not None and kd_ex[1].all():
            print('    VariogramAdam: excess %.2g to %.2g over the six step sizes; final test NLL spread %.4f' %
                  (kd_ex[2].min(), kd_ex[2].max(), kd_ex[2].max() - kd_ex[2].min()))
    if drawn_d:
        print('(d) selected step sizes and final test NLL on SVHN r=3:')
        for m in drawn_d:
            rr = best[key][m]
            at = re.search(r'epoch (\d+)', rr['status'] or '')
            c = [q['test'] for q in rr['curve'] if q.get('test') is not None]
            print('    %-11s eta=%-5g %s; largest test NLL after epoch 1: %.3f' % (
                m, rr['lr'], 'failed at epoch %s (last recorded epoch %s)' % (at.group(1) if at else '?',
                                                                             rr['epochs_done'])
                if rr['failed'] else 'final test NLL %.4f' % rr['test'], max(c[1:]) if len(c) > 1 else float('nan')))
        print('    y-limits [%.3f, %.3f]' % ylim_d)
    if errs is not None:
        print('(e) w>=0 = %s eta=%g (final training NLL %.9f; %s eta=%g: %.9f); VariogramAdam eta=%g' % (
            pos, b[pos]['lr'], b[pos]['train'], *[(m, b[m]['lr'], b[m]['train']) for m in W_POS if m != pos][0],
            b['kadam_d']['lr']))
        print('    block errors of test patches 1, 2 (w>=0, VariogramAdam), %:',
              [tuple(round(100 * x, 1) for x in e) for e in errs])
        print('    pooled block error over the test patches: w>=0 %.1f%%, VariogramAdam %.1f%%, VariogramAdam-N %s' %
              (100 * b[pos]['inpaint_block'], 100 * b['kadam_d']['inpaint_block'],
               '%.1f%%' % (100 * b['ours_ng']['inpaint_block']) if 'ours_ng' in b and not b['ours_ng']['failed']
               else '-'))
    print('saved fig_gff_mb')


if __name__ == '__main__':
    main()
