"""Appendix figure (figures/output/fig_minibatch_all.pdf, fig:mb-all): Gaussian free fields of 16x16 image patches trained
with minibatch gradients (4000 patches per step, five steps per epoch, 2000 epochs, cosine schedule), all six problems:
CIFAR-10, SVHN and Fashion-MNIST with graph radius r = 2 and 3 (one column each, (a)-(f)).

Top row: excess test NLL after 2000 epochs (final test NLL minus the lowest final test NLL of all runs on the same
problem) against the step size; values below 1e-4 are drawn on the dashed line; VariogramAdam-N runs only at its
Fisher-scoring step size eta = 2 (star). The strip above each panel marks the failed runs, whose loss became
non-finite, with the geometry and glyphs of Figure 3 (fig_stepsize.py) and Figure 4 (fig_gff_mb.py): one row per
method that fails on any of the six problems, top to bottom in legend order, glyphs in the method colours, the method
markers left of strip (a) name the rows, 'failed' is written in strip (a); x = the run left K (Adam and Adam +
clamping, on the raw weights: the loss is non-finite exactly when the Cholesky test of L(w) + P fails), + = the run
diverged (Adam on log-weights keeps w > 0, so it cannot leave K).
Bottom row: test NLL during training, every method at its selected step size (lowest final training NLL; a method that
failed at every step size is shown at its smallest one, with its failure glyph at the last recorded epoch). The two
radii of a dataset share the y axis (tick labels on the left panel of the pair: per-panel tick labels such as -0.25
left no room between the panels), with limits from the lowest value of any curve of the pair to the highest value at
epoch 1, with 6% margins; no point of any curve lies outside them (checked: the highest later point, a spike of Adam +
backtracking on CIFAR-10 with r = 3, stays below the top).

Drawn with the panel functions of Figure 4 (fig_gff_mb.py), so both figures share styles, legend and conventions.
Reads the runs of final_minibatch (results/minibatch, read through runstore.py) through minibatch_lib; missing problems, methods or runs are skipped
and the panels say what is pending. Prints layout checks and the facts for the caption."""
import re
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from mpl_toolkits.axes_grid1 import make_axes_locatable
import style
from style import FULL
import minibatch_lib as M
import fig_gff_mb as G

PROBLEMS = [('cifar10', 2.0), ('cifar10', 3.0), ('svhn', 2.0), ('svhn', 3.0), ('fmnist', 2.0), ('fmnist', 3.0)]
H = 2.90                    # figure height (in)
WSPACE, HSPACE = 0.40, 0.50
DSN_DY = 0.155              # dataset name: baseline offset (in) above the top of the strips of its two columns


def main():
    runs, best = M.load()
    fig = plt.figure(figsize=(FULL, H), dpi=200)      # dpi of the layout computation (text extents) only
    gs = fig.add_gridspec(2, 6, height_ratios=[1.25, 1.0], wspace=WSPACE, hspace=HSPACE)
    failers = G.failers_of(runs, PROBLEMS)
    ylim = G.sweep_ylim(runs, PROBLEMS)
    glyphs, shown, word = set(), set(), None
    top_axes, strips, bottom_axes, sweeps, curves = [], [], [], {}, {}
    for k, key in enumerate(PROBLEMS):
        ax = fig.add_subplot(gs[0, k], sharey=top_axes[0] if top_axes else None)
        st = make_axes_locatable(ax).append_axes('top', size=G.STRIP_H, pad=G.STRIP_PAD, sharex=ax)
        ref, ex, wd = G.sweep_panel(ax, st, runs, key, failers, ylim, first=(k == 0), glyphs=glyphs)
        sweeps[key] = (ref, ex)
        word = word or wd
        shown.update(ex)
        style.panel_label(st, 'abcdef'[k], r'$r=%g$' % key[1])
        if k % 2 == 0:      # dataset name centred over its two columns
            off = ScaledTranslation(0, DSN_DY, fig.dpi_scale_trans)
            st.text(1 + WSPACE / 2, 1.0, G.DSN[key[0]], transform=st.transAxes + off, ha='center', va='bottom',
                    fontsize=8)
        top_axes.append(ax); strips.append(st)
        # bottom row: the two radii of a dataset share the y axis (tick labels on the left one), limits over both
        pair = [kk for kk in PROBLEMS if kk[0] == key[0]]
        rng = [x for x in (G.curve_range(best, kk) for kk in pair) if x is not None]
        yr = (min(x[0] for x in rng), max(x[1] for x in rng)) if rng else None
        left = key == pair[0]
        axc = fig.add_subplot(gs[1, k], sharey=None if left else bottom_axes[-1])
        drawn, lim = G.curve_panel(axc, best, key, first=(k == 0), ylabel='test NLL', glyphs=glyphs, yrange=yr)
        if not left:
            axc.tick_params(labelleft=False)
        curves[key] = (drawn, lim)
        shown.update(drawn)
        bottom_axes.append(axc)
    leg = G.legend(fig, [m for m in G.METHODS if m in shown], glyphs)
    style.save(fig, 'fig_minibatch_all', legend=leg)
    if word is not None:                    # needs the final layout; the word stays inside the strip
        clear, where = G.place_failed(fig, strips[0], word, len(failers))
        style.save(fig, 'fig_minibatch_all', legend=leg)

    # ------------------------------------------------------------------ layout checks (inches from the bottom left)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = lambda t: t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
    print('figure %.2f x %.2f in | legend %.3f x %.3f in (of %.2f in), x %.3f-%.3f' %
          (FULL, H, ext(leg).width, ext(leg).height, FULL, ext(leg).x0, ext(leg).x1))
    p0, s0, p1 = top_axes[0].get_position(), strips[0].get_position(), bottom_axes[0].get_position()
    print('sweep axes %.3f x %.3f in, strip %.3f in high, %.3f in above the axes; curve axes %.3f x %.3f in'
          % (p0.width * FULL, p0.height * H, s0.height * H, (s0.y0 - p0.y1) * H, p1.width * FULL, p1.height * H))
    if word is not None:
        print("strip (a): 'failed' at the %s, %.2f pt from the nearest glyph" % (where, clear))
    print('gap between the x labels of the top row and the top of the bottom row: %.3f in' %
          (min(ext(a.xaxis.label).y0 for a in top_axes) - max(a.get_position().y1 for a in bottom_axes) * H))
    gaps = []
    for a, b in zip(bottom_axes, bottom_axes[1:]):
        lab = [t for t in b.get_yticklabels() if t.get_visible() and t.get_text()]
        if lab:
            gaps.append(min(ext(t).x0 for t in lab) - a.get_position().x1 * FULL)
    print('bottom row: least gap from an axes to the y tick labels of the next: %.3f in' % min(gaps) if gaps else '')
    titles = sorted([a._left_title for a in fig.axes if a._left_title.get_text()], key=lambda t: ext(t).x0)
    print('title gaps (in):', ['%.3f' % (ext(u).x0 - ext(t).x1) for t, u in zip(titles, titles[1:])])
    print('points outside the y-limits of the bottom row:',
          {G.DSN[k[0]] + ' r=%g' % k[1]: G.clipped(a) for k, a in zip(PROBLEMS, bottom_axes) if G.clipped(a)} or 'none')
    print('texts below 6.5 pt:', G.small_texts(fig) or 'none')
    print('overlapping texts:', G.overlaps(fig) or 'none', '| texts outside the figure:', G.outside(fig) or 'none')

    # ------------------------------------------------------------------ facts for the caption
    print('\n--- facts')
    for key in PROBLEMS:
        ref, ex = sweeps[key]
        name = '%s r=%g' % (G.DSN[key[0]], key[1])
        if ref is None:
            print('%-20s no finite run yet (%d runs in)' % (name, sum(len(v) for v in runs.get(key, {}).values())))
            continue
        rows = runs[key]
        bestrun = min((rr for m in G.METHODS for rr in rows.get(m, {}).values() if not rr['failed']),
                      key=lambda rr: rr['test'])
        print('%-20s reference test NLL %.4f (%s eta=%g); pending: %s (%d runs)' % (
            name, ref, bestrun['method'], bestrun['lr'], G.pending(runs, key) or 'none', G.n_pending(runs, key)))
        for m, (lrs, ok, e) in ex.items():
            how = G.FAIL_LABEL[G.FAIL_MARK[m]].replace(r'$\mathcal{K}$', 'K') if (~ok).any() else '-'
            print('    %-11s runs %d, failed (%s) at %s; excess %s' % (
                m, len(lrs), how, [float(l) for l in lrs[~ok]],
                ', '.join('%g:%.2g' % (l, v) for l, v, o in zip(lrs, e, ok) if o)))
        drawn, lim = curves[key]
        sel = ', '.join('%s %g%s' % (m, best[key][m]['lr'], ' (failed at %s, last recorded epoch %s)' % (
            re.search(r'epoch (\d+)', best[key][m]['status']).group(1), best[key][m]['epochs_done'])
            if best[key][m]['failed'] else '') for m in drawn)
        print('    selected: %s; y-limits %s' % (sel, '[%.3f, %.3f]' % lim if lim else '-'))
        kd = ex.get('kadam_d')
        if kd is not None and kd[1].all():
            print('    VariogramAdam: never failed; excess %.2g to %.2g' % (kd[2].min(), kd[2].max()))
    nrun = {m: sum(len(runs.get(k, {}).get(m, {})) for k in PROBLEMS) for m in G.METHODS}
    nfail = {m: sum(rr['failed'] for k in PROBLEMS for rr in runs.get(k, {}).get(m, {}).values()) for m in G.METHODS}
    print('failed runs / runs:', {m: '%d/%d' % (nfail[m], nrun[m]) for m in G.METHODS})
    print('saved fig_minibatch_all')


if __name__ == '__main__':
    main()
