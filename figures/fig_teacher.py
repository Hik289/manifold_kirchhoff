"""Appendix figure (fig:teacher): suboptimality f(w) - f(w_star) of the Gaussian-free-field objective during
full-batch training (2000 iterations) on four planted models, log-log. Each method is shown with its selected run of
results_lib.load_teacher (lowest final suboptimality over its step sizes; ties at machine precision go to the run
that reaches it first). Damped Newton and L-BFGS use Armijo backtracking with the Cholesky test of K and a constant
step; the other six methods, VariogramAdam-N included, use the cosine schedule (the "sched" of the run configs).

The point at iteration t is the objective evaluated in iteration t, before its update (run_teacher.py logs every
iteration up to 10, then every 10th), so all runs start from the same point at iteration 1.
Machine precision (dashed line, styled as in fig_stepsize.py): suboptimalities below FLOOR = 1e-14 are drawn on the
line, and so are the values below NOISE = 1e-13 that come after a run's first value below FLOOR. These are rounding
noise of the objective: after VariogramAdam-N reaches the floor on the IEEE 300-bus model, its suboptimality
scatters between -1.8e-14 and 4.2e-14. A curve that stays at the floor therefore ends on the line where it first
reaches it, while real rebounds stay visible (Adam + backtracking climbs back to 3.3e-6 in (a)).
Curves that coincide stay visible:
  - Adam is dashed and drawn above Adam + clamping, as in fig_stepsize.py: the two runs are identical in (a), identical
    up to iteration 1250 in (b) and up to 340 in (c), and within a line width of each other everywhere in (a)-(c);
  - Adam + backtracking (thin) is drawn above VariogramAdam (thick), which would cover it from iteration ~610 in (d);
  - Adam on log-weights is drawn above Adam + clamping, which joins it from iteration ~130 in (d).
Prints the selected runs, the coincidences and the facts of the caption.
Reads the runs (results/, see runstore.py) through results_lib.load_teacher (runs of teacher_grid, final_teacher, second, scoring)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
import style
from style import FULL, COLOR, NAME, panel_label, line_kw, legend_handles, fail_handle, save
from results_lib import load_teacher

style.setup()
HEIGHT = 1.65                 # in; the y axis spans 17.5 decades
FLOOR = 1e-14                 # machine precision of the objective, as in the tables and fig_stepsize.py
NOISE = 1e-13                 # after a run's first value below FLOOR, smaller values are rounding noise
YLIM = (1e-15, 3e2)           # the largest suboptimality, at iteration 1 of (d), is 112
YMAJOR = [-14, -10, -6, -2, 2]                     # decades with a labelled tick, as in fig_stepsize.py
PANELS = [('ieee118', 'real', 'IEEE 118-bus, real'),
          ('ieee300', 'sgm4', 'IEEE 300-bus, signed'),
          ('lesmis', 'sgm4', 'Les Misérables, signed'),
          ('complete30', 'sgm4', '$K_{30}$, signed')]
# (key in the data, key in style)
METHODS = [('adam', 'adam'), ('adam_clamp', 'adam_clamp'), ('adam_bt', 'adam_bt'), ('logadam', 'logadam'),
           ('lbfgs_bt', 'lbfgs'), ('newton_bt', 'newton'), ('kadam_d', 'kadam_d'), ('ours_ng', 'ours_ng')]
ADAM_LS = (0, (2.6, 1.5))     # dashed Adam, as in fig_stepsize.py
# drawing order, bottom to top (line_kw puts the baselines at 3 and ours at 5); see the docstring
ZORDER = {'adam_clamp': 3.0, 'lbfgs': 3.1, 'newton': 3.2, 'logadam': 3.3, 'adam': 3.4,
          'kadam_d': 5.0, 'adam_bt': 5.05, 'ours_ng': 5.1}
FLOOR_KW = dict(color=style.GREY, lw=0.6, ls=(0, (3, 2)))      # the machine-precision line of fig_stepsize.py


def curve(r):
    """iterations, the suboptimality as drawn, and the raw suboptimality of one run. Drawn on the floor: the values
    below FLOOR, and the values below NOISE after the run's first value below FLOOR (rounding noise)."""
    it = np.array([q['epoch'] for q in r['curve']], dtype=float)   # full batch: one epoch is one iteration
    raw = np.array([q['train'] for q in r['curve']], dtype=float) - r['fstar']
    sub = np.maximum(raw, FLOOR)
    below = np.flatnonzero(raw < FLOOR)
    if below.size:
        sub[(np.arange(raw.size) > below[0]) & (raw < NOISE)] = FLOOR
    return it, sub, raw


def at_floor(sub):
    """the points not drawn: inside a stretch at the floor (only the points where a curve reaches or leaves it are
    kept, so that the dashed line stands for the stretch and a curve that stays at the floor ends on the line)"""
    low = sub <= FLOOR
    return low & np.r_[False, low[:-1]] & np.r_[low[1:], True]


def main():
    T = load_teacher()
    fig, axs = plt.subplots(1, len(PANELS), figsize=(FULL, HEIGHT), sharey=True, gridspec_kw=dict(wspace=0.09))
    failed, rows = False, []
    for k, (ax, (g, t, title)) in enumerate(zip(axs, PANELS)):
        row = T.get((g, t, 'kl'), {})
        rows.append(row)
        for key, m in METHODS:
            r = row.get(key)
            if r is None or not r['curve']:
                print(f'missing: {key} on {g}/{t}')
                continue
            it, sub, _ = curve(r)
            kw = line_kw(m, label=False)
            kw['zorder'] = ZORDER[m]
            if m == 'adam':
                kw['ls'] = ADAM_LS
            ax.plot(it, np.where(at_floor(sub), np.nan, sub), **kw)
            if r['diverged']:                                         # none of the selected runs left the cone
                failed = True
                ax.plot(it[-1], sub[-1], ls='none', marker='x', color=COLOR[m], ms=3.6, mew=1.0, zorder=7,
                        clip_on=False)
            assert np.all((sub >= YLIM[0]) & (sub < YLIM[1]) | ~np.isfinite(sub)), (g, key)   # nothing clipped
            assert it[0] >= 1 and it[-1] <= 2000, (g, key, it[0], it[-1])
        ax.axhline(FLOOR, zorder=2, **FLOOR_KW)          # above the grid, below the curves
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(1, 2000); ax.set_ylim(*YLIM)
        ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        ax.set_xticklabels(['1', '10', '100', '1000'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in YMAJOR]))
        ax.yaxis.set_minor_locator(FixedLocator([10.0 ** e for e in range(-14, 3) if e not in YMAJOR]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('iteration')
        panel_label(ax, 'abcd'[k], title)
        if k:
            ax.tick_params(labelleft=False)
    axs[0].set_yticklabels([f'$10^{{{e}}}$' if e >= 0 else f'$10^{{-{-e}}}$' for e in YMAJOR])
    axs[0].set_ylabel('suboptimality')
    hs = legend_handles([m for _, m in METHODS])
    hs[[h.get_label() for h in hs].index(NAME['adam'])].set_linestyle(ADAM_LS)
    hs.append(Line2D([], [], label='machine precision', **FLOOR_KW))
    if failed:
        hs.append(fail_handle())
    leg = fig.legend(handles=hs, loc='upper center', ncol=5)
    save(fig, 'fig_teacher', legend=leg)
    report(T, rows, axs)
    print('saved')


def report(T, rows, axs):
    """facts for the caption and the text, all from the plotted runs"""
    h_in = axs[0].get_position().height * HEIGHT
    pt_per_dec = h_in * 72 / np.log10(YLIM[1] / YLIM[0])
    print(f'axes height {h_in:.3f} in: {pt_per_dec:.2f} pt per decade, a 0.9 pt line covers '
          f'{0.9 / pt_per_dec:.2f} decades')
    for (g, t, title), row in zip(PANELS, rows):
        r0 = row['adam']
        print(f'== ({g}, {t}) {title}: n={r0["n"]} m={r0["m"]} negative planted edges {r0["teacher_info"]["neg"]}')
        for key, m in METHODS:
            r = row[key]
            it, sub, raw = curve(r)
            below = np.flatnonzero(raw < FLOOR)
            line = (f'  {key:11s} step size {r["lr"]:<6g} start {raw[0]:.3g}  final {raw[-1]:.3g}  '
                    f'left K: {r["diverged"]}  first below 1e-14 at ')
            if below.size:
                later = raw[below[0] + 1:]
                noise = (later >= FLOOR) & (later < NOISE)
                line += (f'{int(it[below[0]])}; the {later.size} later points: {later.min():.2g} to {later.max():.2g}, '
                         f'{int(noise.sum())} in [1e-14, 1e-13) drawn on the line, '
                         f'{int((later >= NOISE).sum())} at or above 1e-13 (rebounds, drawn)')
                if later.size and (later >= NOISE).any():
                    line += f', largest {later.max():.2g} at iteration {int(it[below[0] + 1 + np.argmax(later)])}'
                drawn = np.flatnonzero(~at_floor(sub))
                line += f'; the drawn curve ends at iteration {int(it[drawn[-1]])}'
            else:
                line += 'never'
            print(line)
        # coinciding curves: identical values, and separation at print size
        for a, b in (('adam', 'adam_clamp'), ('adam_clamp', 'logadam'), ('adam_bt', 'kadam_d'), ('adam', 'lbfgs_bt')):
            ita, sa, ra = curve(row[a]); _, sb, rb = curve(row[b])
            same = ra == rb
            sep = np.abs(np.log10(sa) - np.log10(sb)) * pt_per_dec          # pt at print size
            apart = np.where(sep[1:] > 0.9)[0] + 1                           # after the common start
            if not len(apart):
                joined = 'everywhere'
            elif apart[-1] + 1 < len(ita):
                joined = f'from iteration {int(ita[apart[-1] + 1])}'
            else:
                joined = 'not at the end'
            print(f'  {a} vs {b}: identical {"throughout" if same.all() else f"before iteration {int(ita[np.argmin(same)])}"}'
                  f'; within a line width (0.9 pt) {joined}, largest separation {sep.max():.2f} pt; '
                  f'final {ra[-1]:.4g} vs {rb[-1]:.4g}')
        fs = [row[key]['fstar'] for key, _ in METHODS]
        print(f'  f(w_star) of the runs: spread {max(fs) - min(fs):.2g}')
    keys = sorted(k for k in T if k[2] == 'kl')
    for m in ('ours_ng', 'newton_bt', 'lbfgs_bt', 'kadam_d'):
        hits = {f'{k[0]}/{k[1]}': T[k][m]['hit'] for k in keys if m in T[k]}
        fin = [h for h in hits.values() if np.isfinite(h)]
        print(f'{m}: below 1e-14 on {len(fin)} of {len(hits)} planted problems; first logged iteration below 1e-14: '
              f'median {np.median(fin) if fin else None}, max {max(fin) if fin else None}')
    # the noise rule over all sixteen problems: largest value after the first one below 1e-14, except rebounds
    worst = []
    for k in keys:
        for key, r in T[k].items():
            if not r['curve']:
                continue
            _, _, raw = curve(r)
            below = np.flatnonzero(raw < FLOOR)
            if below.size:
                later = raw[below[0] + 1:]
                if later.size and later.max() < NOISE:
                    worst.append((later.max(), f'{k[0]}/{k[1]} {key}'))
                elif later.size:
                    print(f'rebound after the floor: {k[0]}/{k[1]} {key} up to {later.max():.2g}')
    worst.sort(reverse=True)
    print('largest values after the first one below 1e-14 (runs without a rebound): '
          + ', '.join(f'{v:.2g} ({s})' for v, s in worst[:4]))


if __name__ == '__main__':
    main()
