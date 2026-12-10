"""Figure: Gaussian free field of 16x16 image patches (r = 3) with exact gradients (appendix, fig:gff-full).
(a) median edge weight w_e of the maximum-likelihood (ML) fit, by pixel offset; (b) test NLL during training, every
method with its selected step size, L-BFGS and the ML fit; (c) inpainting of the central block by the conditional
mean of the field learned with w >= 0 and with VariogramAdam, with the relative squared error of each block.
GFF_DS=svhn writes figures/output/fig_gff_svhn.{pdf,png}; GFF_DS=cifar10 (default) writes figures/output/fig_gff.{pdf,png}."""
import os, collections, json
import numpy as np
import matplotlib
matplotlib.use('Agg')                   # the layout depends on text extents: the same renderer everywhere
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import Bbox
from mpl_toolkits.axes_grid1 import make_axes_locatable
import style
from style import COLOR, NAME, SHORT, FULL, NAVY, panel_label
from results_lib import load_gff
import runstore as RS

style.setup()
DS = os.environ.get('GFF_DS', 'cifar10')
row = load_gff()[(DS, 16, 3.0)]
H = 1.80                        # figure height (in)
NUMFS = 6.5                     # in-plot numbers: cell values, end-of-line values, block errors
MINUS = '−'


def num(v, fmt):
    return (fmt % v).replace('-', MINUS)


def ink(c, f=0.3):
    """colour c blended with black by f: text in the colour of a line, with enough contrast on white"""
    return tuple((1 - f) * np.array(matplotlib.colors.to_rgb(c)))


def load(meth):
    return RS.load(row[meth]['file'])


# Adam + clamping and Adam on log-weights end at the same fit and are drawn as one line, w >= 0: the run drawn (curve
# and inpainting examples) is Adam on log-weights
POS = 'logadam'
CURVES = ['adam', 'adam_bt', POS, 'lbfgs', 'kadam_d', 'ours_ng']        # in style.ORDER
RUN = {'lbfgs': 'lbfgs_bt'}                                             # data key of a style key
LABEL = {POS: r'$w\geq0$'}

fig = plt.figure(figsize=(FULL, H), dpi=200)      # dpi of the layout computation (text extents) only
# columns: (a) | colour bar and y labels | (b) | end-of-line values | (c); (a) is wide enough for the map to take the
# full height of the row
gs = fig.add_gridspec(1, 5, width_ratios=[1.25, 0.83, 1.98, 0.47, 1.85], wspace=0.0)

# ------------------------------------------------------------------ (a) median edge weight of the ML fit by pixel offset
# the maximum-likelihood (ML) fit: VariogramAdam-N converges to it. Its training NLL, the lowest of all runs, is constant
# to 1e-10 from iteration 220 on (CIFAR-10: 120); on SVHN the three runs of the superseded Fisher-scoring variant
# (ours_ng, step sizes 1, 2 and 4) take other paths and end at bitwise the same weights. The first-order runs stop short
# of it after 2000 iterations, with other weights (VariogramAdam on SVHN: 7 of the 14 offset medians have the other sign).
ax_a = ax = fig.add_subplot(gs[0, 0])
d = load('ours_ng')
w = np.array(d['w_final']); E = np.array(d['edges']); k = d['patch']
acc = collections.defaultdict(list)
for (i, j), we in zip(E, w):
    yi, xi = divmod(int(i), k); yj, xj = divmod(int(j), k)
    dy, dx = yi - yj, xj - xi           # image orientation: dy > 0 is up (pixel rows are numbered downwards)
    acc[(dy, dx)].append(we); acc[(-dy, -dx)].append(we)
R = 3
S = np.full((2 * R + 1, 2 * R + 1), np.nan)
for (dy, dx), v in acc.items():
    if abs(dy) <= R and abs(dx) <= R:
        S[dy + R, dx + R] = np.median(v)
S_raw = S.copy()
UNIT = 10.0 ** max(0, int(np.floor(np.log10(np.nanmax(np.abs(S))))) - 1)    # cells hold at most two digits
S = S / UNIT
lo, hi = np.nanmin(S), np.nanmax(S)
norm = TwoSlopeNorm(0.0, lo, hi)         # each sign spans its own full colour range
cmap = plt.get_cmap('RdBu')
im = ax.imshow(S, cmap=cmap, norm=norm, origin='lower', interpolation='nearest')
ax.grid(False)
for (r_, c_), v in np.ndenumerate(S):
    if np.isfinite(v):
        rgb = cmap(norm(v))
        dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
        ax.text(c_, r_, num(round(v), '%d'), ha='center', va='center', fontsize=NUMFS,
                color='white' if dark else 'black')
ax.add_patch(Rectangle((R - 0.32, R - 0.32), 0.64, 0.64, color='black', lw=0))      # the reference pixel
ax.set_xticks([0, R, 2 * R]); ax.set_xticklabels([r'$-3$', '0', '3'])
ax.set_yticks([0, R, 2 * R]); ax.set_yticklabels([r'$-3$', '0', '3'])
ax.set_xlabel(r'offset $\Delta x$'); ax.set_ylabel(r'offset $\Delta y$')
div = make_axes_locatable(ax)
div.set_anchor('N')                      # top of the map level with the tops of (b) and (c)
cax = div.append_axes('right', size='6%', pad=0.05)
cax.grid(False)
cb = fig.colorbar(im, cax=cax)
loc = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
cb.set_ticks(sorted(set(t for t in list(loc.tick_values(lo, 0)) + list(loc.tick_values(0, hi)) if lo <= t <= hi)))
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: num(v, '%g')))
cb.ax.tick_params(length=2, pad=1.2)
cb.outline.set_linewidth(0.5)
cb.set_label(r'median $w_e$' + ('' if UNIT == 1 else r'$\,/\,%g$' % UNIT), labelpad=2)
panel_label(ax, 'a', r'Median $w_e$ of the ML fit')

# ------------------------------------------------------------------ (b) test NLL during training
ax_b = ax = fig.add_subplot(gs[0, 2])
ends, vals, failed = [], [], False
for m in CURVES:
    r = row.get(RUN.get(m, m))
    if r is None or not r['curve']:
        continue
    it = np.array([q['epoch'] for q in r['curve']]); te = np.array([q['test'] for q in r['curve']])
    ax.plot(it, te, **style.line_kw(m, label=False))
    vals.extend(te[np.isfinite(te)])
    if r['diverged'] or not np.isfinite(r['train']):
        ax.plot(it[-1], te[-1], 'x', color=COLOR[m], ms=3.6, mew=1.0, zorder=6)
        failed = True
    else:
        ends.append((te[-1], m))
# test NLL of the ML fit, the final value of VariogramAdam-N (see (a))
ml = row['ours_ng']['test']
c_ng = row['ours_ng']['curve']                  # the dotted line ends where VariogramAdam-N's curve meets it
hit = next((q['epoch'] for q in c_ng if abs(q['test'] - ml) < 1e-3), 2000)
ax.plot([1, hit], [ml, ml], color=NAVY, lw=0.8, ls=(0, (1, 1.4)), zorder=2)
ax.annotate('ML fit', xy=(0, ml), xycoords=('axes fraction', 'data'), xytext=(2.5, 1.0), textcoords='offset points',
            color=NAVY, fontsize=NUMFS, ha='left', va='bottom')
lo_b, hi_b = min(min(vals), ml), max(vals)
ax.set_ylim(lo_b - 0.06 * (hi_b - lo_b), hi_b + 0.03 * (hi_b - lo_b))
ax.yaxis.set_major_locator(MultipleLocator(0.5))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: num(v, '%g')))
ax.set_xscale('log'); ax.set_xlim(1, 2000)
ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(['1', '10', '100', '1000'])
ax.set_xlabel('iteration'); ax.set_ylabel('test NLL (nats / pixel)')
panel_label(ax, 'b', 'Test NLL during training')


def end_labels(ax, ends, gap=7.0, lead=3.0):
    """Final values right of the end of the curves, in darker shades of the curve colours (contrast at least 5:1 on
    white). Values closer than `gap` points are
    moved apart, in order, by the least total squared displacement (pool adjacent violators); if a label has to move
    by more than `lead` points, the labels move further right and the moved ones get leader lines.
    Needs the final height of the axes: call after the layout. Returns the displacements in points."""
    ends = sorted(ends)
    y0, y1 = ax.get_ylim()
    s = ax.get_position().height * fig.get_size_inches()[1] * 72 / (y1 - y0)      # points per data unit
    v = np.array([e for e, _ in ends]) * s
    off = gap * np.arange(len(v))
    pools = []                                     # [sum, count] of runs of v - off that are fitted by one value
    for x in v - off:
        pools.append([x, 1])
        while len(pools) > 1 and pools[-2][0] * pools[-1][1] > pools[-1][0] * pools[-2][1]:
            sm, ct = pools.pop(); pools[-1][0] += sm; pools[-1][1] += ct
    shift = np.repeat([sm / ct for sm, ct in pools], [ct for _, ct in pools]) + off - v
    far = np.abs(shift).max() > lead
    for (val, m), dv in zip(ends, shift):
        arrow = dict(arrowstyle='-', lw=0.5, color=COLOR[m], shrinkA=0, shrinkB=0.5) if far and abs(dv) > 0.5 else None
        ax.annotate(num(val, '%.3f'), xy=(1, val), xycoords=('axes fraction', 'data'), xytext=(8 if far else 2.5, dv),
                    textcoords='offset points', ha='left', va='center', fontsize=NUMFS, color=ink(COLOR[m]),
                    annotation_clip=False, arrowprops=arrow)
    return shift


# ------------------------------------------------------------------ (c) inpainting of the central block
# an empty axes in the gridspec carries the panel title; the thumbnails are placed at draw time: three rows from the top
# of this axes (below a band for the column headers) down to the bottom of the figure, four columns across its width
frame = fig.add_subplot(gs[0, 4]); frame.axis('off')
panel_label(frame, 'c', 'Inpainting the central block')
HEAD, GY, FOOT, GXMIN = 0.13, 0.125, 0.14, 0.10     # header band, row gap, band under the last row, least column gap
                                                    # (in); the row gaps and FOOT hold the block errors


def thumb_box(i, j):
    """Locator (figure fraction) of the thumbnail of example i in column j."""
    def locate(ax, renderer):
        W_, H_ = fig.get_size_inches()
        f = frame.get_position()
        top, x0, wd = f.y1 * H_, f.x0 * W_, f.width * W_
        th = min((top - HEAD - FOOT - 2 * GY) / 3, (wd - 3 * GXMIN) / 4)
        gx = (wd - 4 * th) / 3
        return Bbox.from_bounds((x0 + j * (th + gx)) / W_, (top - HEAD - (i + 1) * th - i * GY) / H_, th / W_, th / H_)
    return locate


ex_o = load('kadam_d')['inpaint_examples']
ex_p = load(POS)['inpaint_examples']
q = k // 4
blk = np.zeros((k, k), bool); blk[q:k - q, q:k - q] = True
heads = ['observed', LABEL[POS], SHORT['kadam_d'], 'truth']
YELLOW = '#f2c14e'                       # the missing block: filled in the observed patch, outlined elsewhere (as in
gray = plt.get_cmap('gray').copy(); gray.set_bad(YELLOW)      # fig_gff_mb)


def block_err(true, pred):
    """squared error over the central block relative to the energy of the true block"""
    return ((pred[blk] - true[blk]) ** 2).sum() / (true[blk] ** 2).sum()


errs, thumbs = [], []
for i in range(3):                       # the first three test patches
    t = np.array(ex_o['true'][i]).reshape(k, k)
    po = np.array(ex_o['pred'][i]).reshape(k, k)
    pp = np.array(ex_p['pred'][i]).reshape(k, k)
    obs = t.copy(); obs[blk] = np.nan
    errs.append((block_err(t, pp), block_err(t, po)))
    for j, (img, err) in enumerate([(obs, None), (pp, errs[-1][0]), (po, errs[-1][1]), (t, None)]):
        a = frame.inset_axes([0, 0, 1, 1])
        a.set_axes_locator(thumb_box(i, j))
        a.imshow(img, cmap=gray, vmin=t.min(), vmax=t.max(), interpolation='nearest')
        if j > 0:
            a.add_patch(Rectangle((q - 0.5, q - 0.5), k - 2 * q, k - 2 * q, fill=False, ec=YELLOW, lw=0.8))
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4)
        if i == 0:
            a.set_title(heads[j], fontsize=7, pad=2.0)
        if err is not None:
            a.annotate('%.0f%%' % (100 * err), xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -1.5),
                       textcoords='offset points', ha='center', va='top', fontsize=NUMFS)
        thumbs.append(a)

handles = style.legend_handles(CURVES)
for h in handles:
    if h.get_label() == NAME[POS]:
        h.set_label(LABEL[POS])
if failed:
    handles.append(style.fail_handle())
leg = fig.legend(handles=handles, loc='upper center', ncol=len(handles))
name = 'fig_gff' if DS == 'cifar10' else 'fig_gff_' + DS
style.save(fig, name, legend=leg)        # lays the axes out; the end-of-line values need the final height of (b)
shift = end_labels(ax_b, ends)
style.save(fig, name, legend=leg)

fig.canvas.draw()                        # checks of the layout, in inches from the bottom-left corner
rd = fig.canvas.get_renderer()
ext = lambda a: a.get_window_extent(rd).transformed(fig.dpi_scale_trans.inverted())
pa, pb, pf, th = ext(ax_a), ext(ax_b), ext(frame), ext(thumbs[0])
hd = [ext(a.title) for a in thumbs[:4]]
c_x0 = min([h.x0 for h in hd] + [ext(a).x0 for a in thumbs])
print('saved %s | (b) axes %.3f x %.3f in | tops: (a) %.3f, (b) %.3f, (c) %.3f, (c) headers %.3f in | thumbnail %.3f in'
      % (name, pb.width, pb.height, pa.y1, pb.y1, pf.y1, max(h.y1 for h in hd), th.width))
print('map cell %.3f in | lowest text: (a) %.3f, (b) %.3f, (c) %.3f in'
      % (pa.width / S.shape[1], ext(ax_a.xaxis.label).y0, ext(ax_b.xaxis.label).y0,
         min(ext(t).y0 for a in thumbs for t in a.texts)))
print('ink gaps (in): colour bar to (b) y label %.3f, end labels to (c) %.3f, between (c) headers %s, thumbnail columns '
      '%.3f' % (ext(ax_b.yaxis.label).x0 - cax.get_tightbbox(rd).transformed(fig.dpi_scale_trans.inverted()).x1,
                c_x0 - max(ext(t).x1 for t in ax_b.texts), ', '.join('%.3f' % (b.x0 - a.x1) for a, b in zip(hd, hd[1:])),
                ext(thumbs[1]).x0 - ext(thumbs[0]).x1))
print('end-label shifts (pt):', ', '.join('%s %+.1f' % (m, s) for (_, m), s in zip(sorted(ends), shift)))
print('ML fit (test NLL of VariogramAdam-N): %.6f; its curve meets it at iteration %d' % (ml, hit))
print('(a) medians of the ML fit (unit %g): %s' % (UNIT, ', '.join(
    '(%+d,%+d) %.2f' % (dy, dx, S_raw[dy + R, dx + R]) for dy in range(0, R + 1) for dx in range(-R, R + 1)
    if (dy > 0 or dx > 0) and np.isfinite(S_raw[dy + R, dx + R]))))
print('block errors (w>=0, VariogramAdam), %:', [tuple(round(100 * e, 2) for e in p) for p in errs])
