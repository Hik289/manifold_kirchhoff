"""Figure 3 (main text): robustness to the step size, and recovery of a signed planted model.

(a)-(c) Final suboptimality f(w) - f(w_star) of the Gaussian-free-field objective after 2000 full-batch iterations,
for each of the eleven step sizes, on three planted models; values below machine precision (1e-14) are drawn on the
dashed line (styled as in fig_teacher.py). The baselines use Adam's default eps = 1e-8. Adam is drawn dashed on top:
wherever it stays in K it coincides with Adam + backtracking, and with Adam + clamping except at eta = 0.03 in (a)
and eta = 0.01 in (b).
The strip above each panel marks the failed runs, whose objective became non-finite: one row per method that fails
anywhere, in legend order (top to bottom: Adam, Adam + clamping, Adam on log-weights), glyphs in the method colours;
the method markers left of strip (a) name the rows. The glyph says how the run failed:
  x  left K: Adam and Adam + clamping, on the raw weights, stop when the Cholesky test of L(w) + P fails, i.e. when
     the iterate is no longer in K (the two runs fail at the same step sizes everywhere, and at the same iteration
     except 98 against 99 at eta = 0.1 in (a));
  +  diverged: Adam on log-weights keeps w = exp(theta) > 0, so it cannot leave K; its runs at eta >= 10 blew up
     (eta = 10: the objective rises 126-fold in (a), 33-fold in (b) and 8576-fold in (c) in the first step, then is
     non-finite at iteration 9, 8 and 21; eta = 30 and 100: non-finite after the first step). The objective
     (experiments/run_teacher.py) is +inf exactly when the Cholesky test of L(w) + P fails, which for positive weights on a
     connected graph can only happen in floating point: these failures are numerical.
(d) Learned against planted edge weights on the signed Les Miserables model, every edge, for the best step size of
Adam on log-weights and of VariogramAdam (symlog axes, linear in [-1, 1], limits from the data).

Data: the runs of teacher_grid (eleven step sizes; the baselines with Adam's default eps = 1e-8, as in the
step-size table of the appendix; the eps = 1e-16 runs, method names ending in _e16, are not shown) and
the runs of lr_sweep (the same runs for the step sizes 1e-3 to 3, with the learned weights saved). Prints the
failed runs of every panel and the recovery errors of (d)."""
import os, glob, json, math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory, offset_copy
from mpl_toolkits.axes_grid1 import make_axes_locatable
import style
from style import FULL, NAME, COLOR
import runstore as RS
style.setup()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = RS.DATA                      # results/ (see runstore.py)
METHODS = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d']
PANELS = [('lesmis', 'sgm4', 'Les Misérables, signed'),
          ('ieee300', 'sgm4', 'IEEE 300-bus, signed'),
          ('ieee118', 'real', 'IEEE 118-bus, real')]
RECOVERY = ('lesmis', 'sgm4')
SCATTER = ['kadam_d', 'logadam']          # methods shown in (d)
HEIGHT = 1.65                             # in; FULL x 1.5 plus the failure strips
FLOOR = 1e-14                             # machine precision of the objective
YLIM = (7e-16, 6e2)                       # sweep panels: markers at the floor and at the largest value (51) fit inside
XLIM = (6e-4, 1.7e2)
ADAM_LS = (0, (2.6, 1.5))                 # Adam is hidden under Adam + clamping / backtracking: dashed, on top
STRIP_H, STRIP_PAD = 0.19, 0.025          # failure strip height and gap above the sweep axes (in)
# failure glyphs (see the docstring): x = left K (raw weights), + = diverged (log-weights stay positive); the + is
# drawn larger so that its arms are about as long as those of the x
FAIL_MARK = {'adam': 'x', 'adam_clamp': 'x', 'logadam': '+'}
FAIL_LABEL = {'x': r'left $\mathcal{K}$', '+': 'diverged'}
FAIL_KW = {'x': dict(ms=3.0, mew=1.0), '+': dict(ms=3.7, mew=1.0)}
ROWLAB_DX, ROWLAB_MS = 4.0, 2.7           # row labels (method markers) left of strip (a): offset of their centre and
                                          # size (pt); a little smaller than in the legend, so that the stack stays airy
NEGSHADE = '#ebeff6'                      # half-plane of the negative planted edges
FLOOR_KW = dict(color=style.GREY, lw=0.6, ls=(0, (3, 2)), zorder=2)   # as fig_teacher.py; above the grid (1.5)
# Adam, Adam + clamping and Adam + backtracking coincide at small step sizes: clamping above backtracking, and Adam
# dashed on top of both, so that every line stays visible
ZORDER = {'adam_bt': 0.0, 'adam_clamp': 0.1, 'logadam': 0.2, 'adam': 0.5}


def _read(path):
    d = RS.load(path)
    fin = d.get('final') or {}
    tr, fs = fin.get('train'), d.get('fstar_teacher')
    ok = (not d.get('diverged')) and tr is not None and math.isfinite(tr)
    return d, ok, (tr - fs) if ok else float('nan')


def load_sweep(g, t):
    """{method: {step size: (ok, suboptimality)}} from the teacher-grid runs (2000 iterations each)."""
    out = {m: {} for m in METHODS}
    for f in RS.glob(os.path.join(DATA, 'teacher_grid', 'runs', f'{g}_{t}_kl_*_lr*.json')):
        d, ok, sub = _read(f)
        m = d['config']['method']
        if m in out:
            assert d['config']['epochs'] == 2000, f
            out[m][float(d['config']['lr'])] = (ok, sub)
    assert all(len(v) == 11 for v in out.values()), {m: sorted(v) for m, v in out.items()}
    return out


def load_weights(g, t, meth, lr):
    """planted and learned weights of one run (lr_sweep saved them); checked against the teacher-grid run."""
    for f in RS.glob(os.path.join(DATA, 'lr_sweep', f'{g}_{t}_kl_{meth}_lr*.json')):
        d, ok, sub = _read(f)
        if d['config']['method'] == meth and float(d['config']['lr']) == lr:
            return np.array(d['w_teacher']), np.array(d['w_final']), sub
    raise FileNotFoundError((g, t, meth, lr))


def sweep_panel(ax, runs, first):
    for m in METHODS:
        row = runs[m]
        lrs = np.array(sorted(row))
        ok = np.array([row[l][0] for l in lrs])
        y = np.array([max(row[l][1], FLOOR) if row[l][0] else np.nan for l in lrs])
        kw = style.marker_kw(m)
        kw['zorder'] += ZORDER.get(m, 0)
        if m == 'adam':
            kw['ls'] = ADAM_LS
        ax.plot(lrs, y, **kw)
        assert np.all((y[ok] > YLIM[0]) & (y[ok] < YLIM[1])), (m, y)
    ax.axhline(FLOOR, **FLOOR_KW)
    ax.set_xscale('log'); ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1e1]))
    ax.set_xticklabels([r'$10^{-3}$', r'$10^{-1}$', r'$10^{1}$'])
    ax.xaxis.set_minor_locator(FixedLocator([1e-2, 1e0, 1e2])); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'step size $\eta$')
    if first:
        # (a)-(c) share this y axis: set it up once (set_yscale on a sibling would reset the tick labels)
        ax.set_yscale('log'); ax.set_ylim(*YLIM)
        ax.yaxis.set_major_locator(FixedLocator([1e-14, 1e-10, 1e-6, 1e-2, 1e2]))
        ax.set_yticklabels([r'$10^{-14}$', r'$10^{-10}$', r'$10^{-6}$', r'$10^{-2}$', r'$10^{2}$'])
        ax.yaxis.set_minor_locator(FixedLocator([10.0 ** k for k in range(-14, 3) if k % 4 != 2]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel('final suboptimality')
        # white halo: the grid lines at 1e-3 and 1e-1 do not run through the letters
        ax.text(1.0e-3, FLOOR * 10 ** 0.65, 'machine precision', fontsize=6.5, color=style.GREY, ha='left',
                va='bottom', path_effects=[pe.withStroke(linewidth=1.6, foreground='white')])
    else:
        ax.tick_params(labelleft=False)


def strip_panel(st, runs, failers, first):
    """failure strip: one row per method that fails anywhere (top to bottom in legend order), glyphs in the method
    colours, x where the run left K and + where it diverged"""
    row = {m: len(failers) - 1 - k for k, m in enumerate(failers)}
    for m in failers:
        bad = sorted(l for l, v in runs[m].items() if not v[0])
        if bad:
            mk = FAIL_MARK[m]
            st.plot(bad, np.full(len(bad), row[m]), ls='none', marker=mk, color=COLOR[m], zorder=3, **FAIL_KW[mk])
    st.set_facecolor(style.FAILBAND)
    st.grid(False)
    for s in st.spines.values():
        s.set_visible(False)
    st.set_ylim(-0.5, len(failers) - 0.5)
    st.set_yticks([])
    st.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    if first:
        st.text(0.025, 0.5, 'failed', transform=st.transAxes, fontsize=7, color=style.FAILRED, ha='left',
                va='center')
        # row labels: each method's own (hollow) marker, just left of the strip
        tr = offset_copy(blended_transform_factory(st.transAxes, st.transData), fig=st.figure, x=-ROWLAB_DX,
                         units='points')
        for m in failers:
            kw = style.marker_kw(m)
            st.plot([0], [row[m]], transform=tr, clip_on=False, ls='none', marker=kw['marker'], ms=ROWLAB_MS,
                    color=kw['color'], mfc=kw['mfc'], mew=0.75)


def recovery_panel(ax, sweep):
    ax.set_xscale('symlog', linthresh=1, linscale=0.5)
    ax.set_yscale('symlog', linthresh=1, linscale=0.5)
    pts = {}
    for m in SCATTER:
        good = {lr: v[1] for lr, v in sweep[m].items() if v[0]}
        lr = min(good, key=good.get)                         # best step size on the eleven-point grid
        ws, wf, sub = load_weights(*RECOVERY, m, lr)
        assert sub == good[lr], (m, lr, sub, good[lr])
        pts[m] = (ws, wf, lr)
    allv = np.concatenate([np.concatenate([p[0], p[1]]) for p in pts.values()])
    T = ax.xaxis.get_transform()
    tlo, thi = T.transform([allv.min(), allv.max()])
    pad = 0.05 * (thi - tlo)
    lo, hi = T.inverted().transform([tlo - pad, thi + pad])
    ax.axvspan(lo, 0, color=NEGSHADE, lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=style.NAVY, lw=0.6, zorder=2)
    # log-Adam: hollow triangles; VariogramAdam on top as dots smaller than the triangles, so both stay visible
    ws, wf, _ = pts['logadam']
    ax.plot(ws, wf, ls='none', marker=style.MARK['logadam'], ms=3.2, color=COLOR['logadam'], mfc='none', mew=0.6,
            zorder=3)
    ws, wf, _ = pts['kadam_d']
    ax.plot(ws, wf, ls='none', marker=style.MARK['kadam_d'], ms=2.1, color=COLOR['kadam_d'], mew=0, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([-10, -1, 0, 1, 10, 100]))
        a.set_minor_locator(NullLocator())
    labels = [r'$-10$', r'$-1$', r'$0$', r'$1$', r'$10$', r'$100$']
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel(r'planted weight $w_{\star,e}$')
    ax.set_ylabel(r'learned weight $w_e$')
    xc = T.inverted().transform([0.5 * (T.transform([lo])[0] + T.transform([0.0])[0])])[0]
    ax.text(xc, 0.95, r'$w_{\star,e}<0$', transform=ax.get_xaxis_transform(), fontsize=7, color=style.NAVY,
            ha='center', va='top')
    for m, (ws, wf, lr) in pts.items():
        assert lo < min(ws.min(), wf.min()) and max(ws.max(), wf.max()) < hi
    print(f'(d) axis limits [{lo:.3g}, {hi:.3g}]')
    return pts


def main():
    sweeps = [load_sweep(g, t) for g, t, _ in PANELS]
    failers = [m for m in METHODS if any(not v[0] for s in sweeps for v in s[m].values())]
    assert set(failers) <= set(FAIL_MARK), failers
    fig = plt.figure(figsize=(FULL, HEIGHT))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.22, 1.02], wspace=0.09)
    ax0 = None
    for k, ((g, t, title), runs) in enumerate(zip(PANELS, sweeps)):
        ax = fig.add_subplot(gs[0, k], sharey=ax0)
        st = make_axes_locatable(ax).append_axes('top', size=STRIP_H, pad=STRIP_PAD, sharex=ax)
        sweep_panel(ax, runs, first=(k == 0))
        strip_panel(st, runs, failers, first=(k == 0))
        style.panel_label(st, 'abc'[k], title)
        ax0 = ax0 or ax
        assert ax.get_ylim() == YLIM and ax.get_yscale() == 'log'
    ax = fig.add_subplot(gs[0, 4])
    pts = recovery_panel(ax, sweeps[0])
    style.panel_label(ax, 'd', 'Recovery, Les Misérables')
    handles = style.legend_handles(METHODS, markers=True)
    handles[[h.get_label() for h in handles].index(NAME['adam'])].set_linestyle(ADAM_LS)
    for mk in dict.fromkeys(FAIL_MARK[m] for m in failers):       # x (left K), then + (diverged)
        h = style.fail_handle(label=FAIL_LABEL[mk])
        h.set_marker(mk)
        h.set_markersize(h.get_markersize() * FAIL_KW[mk]['ms'] / FAIL_KW['x']['ms'])
        handles.append(h)
    leg = fig.legend(handles=handles, loc='upper center', ncol=len(handles))
    style.save(fig, 'fig_stepsize', legend=leg)
    report(sweeps, pts)
    print('saved')


def report(sweeps, pts):
    """facts for the caption and the text, all from the plotted runs"""
    top = max(v[1] for s in sweeps for row in s.values() for v in row.values() if v[0])
    print(f'largest finite suboptimality {top:.3g} (sets the top of the y axis)')
    for (g, t, _), runs in zip(PANELS, sweeps):
        for m in METHODS:
            bad = sorted(l for l, v in runs[m].items() if not v[0])
            how = FAIL_LABEL[FAIL_MARK[m]] if bad else ''
            print(f'{g:8s} {m:11s} runs {len(runs[m])}  failed (non-finite objective; {how or "-"}) at '
                  f'{len(bad)}: {bad}')
        # Adam (dashed, on top) against the two baselines it can hide: exact equality of the final values
        ok = [l for l, v in sorted(runs['adam'].items()) if v[0]]
        print(f'{g:8s} Adam in K at {len(ok)} step sizes; equals Adam + backtracking at '
              f'{sum(runs["adam"][l][1] == runs["adam_bt"][l][1] for l in ok)}; differs from Adam + clamping at '
              f'{[l for l in ok if runs["adam"][l][1] != runs["adam_clamp"][l][1]]}')
        best = {l: max(v[1], FLOOR) for l, v in runs['kadam_d'].items() if v[0]}     # as drawn
        lb = min(best, key=best.get)
        mid = [best[l] for l in best if 0.3 <= l <= 100]
        print(f'{g:8s} VariogramAdam best {best[lb]:.3g} at eta={lb:g}; for eta in [0.3, 100]: '
              f'{min(mid):.3g} to {max(mid):.3g} (factor {max(mid) / min(mid):.1f}); at machine precision for eta in '
              f'{sorted(l for l in best if best[l] <= FLOOR)}')
        # how Adam on log-weights diverged: objective (and suboptimality) at iteration 1 and after the first step, and
        # the iteration whose objective was non-finite
        for f in sorted(RS.glob(os.path.join(DATA, 'teacher_grid', 'runs', f'{g}_{t}_kl_logadam_lr*.json'))):
            d = RS.load(f)
            if d['config']['method'] != 'logadam' or not d['diverged']:
                continue
            c, fs = d['curve'], d['fstar_teacher']
            o1, o2 = c[0]['train'], (c[1]['train'] if len(c) > 1 else float('nan'))
            print(f'{g:8s} logadam eta={d["config"]["lr"]:g}: objective {o1:.3g} at iteration 1, {o2:.3g} after the '
                  f'first step ({o2 / o1:.1f}-fold; suboptimality {(o2 - fs) / (o1 - fs):.1f}-fold); {d["status"]}')
    for m, (ws, wf, lr) in pts.items():
        neg = ws < 0
        rel = np.abs(wf - ws) / np.abs(ws)
        flip = np.flatnonzero(np.sign(wf) != np.sign(ws))
        jp = np.argmax(np.where(neg, -np.inf, rel))
        print(f'(d) {m}: eta={lr:g} edges shown={ws.size} negative={neg.sum()} learned<0: {(wf < 0).sum()}; '
              f'relative error on the negative edges: median {np.median(rel[neg]):.3g}, max {rel[neg].max():.3g}; '
              f'positive edges: median {np.median(rel[~neg]):.3g}, max {rel[jp]:.3g} (planted {ws[jp]:.3g}, learned '
              f'{wf[jp]:.3g}); all edges: median {np.median(rel):.3g}; '
              f'||w-w*||/||w*|| {np.linalg.norm(wf - ws) / np.linalg.norm(ws):.3g}')
        print(f'    sign errors {flip.size}' + (f' (planted -> learned: '
              f'{", ".join(f"{ws[i]:.3g} -> {wf[i]:.2g}" for i in flip[:3])}{", ..." if flip.size > 3 else ""})'
              if flip.size else '') + f'; learned weights on the negative edges {wf[neg].min():.2g} to '
              f'{wf[neg].max():.2g}; positive planted edges learned below 0.1: {(wf[~neg] < 0.1).sum()} of '
              f'{(~neg).sum()} (planted up to {ws[~neg][wf[~neg] < 0.1].max():.3g}; {(ws[~neg] < 0.1).sum()} are '
              f'planted below 0.1)')
    w_all = pts['kadam_d'][0]
    print(f'(d) planted weights: negative {w_all[w_all < 0].min():.4g} to {w_all[w_all < 0].max():.4g}; positive '
          f'{w_all[w_all > 0].min():.3g} to {w_all[w_all > 0].max():.3g} ({(w_all > 30).sum()} above 30)')


if __name__ == '__main__':
    main()
