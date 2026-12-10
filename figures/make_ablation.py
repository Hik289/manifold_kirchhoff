"""Ablation table (tab:ablation): frame moments against moments in edge units, the trust radius, no trust region.
Every variant uses the best of the common step-size grid (10^-3 ... 100, eleven step sizes) by the final training
objective. The column of VariogramAdam (rho = 0.5) is absolute; every other column is the change from it (planted
models: log10 of the final suboptimality; image patches: test NLL), shaded when it is worse or better by at least
one decade or 0.01 nats (results_lib.change). A variant that fails at every step size shows 'left K' when every one
of its runs left the cone (results_lib.left_cone), 'failed' otherwise. Row 'SVHN, minibatch': the minibatch grids
(minibatch_lib, six step sizes, lowest final training NLL on the full training set); it is left out unless the
grids of all variants are complete. Summary rows: planted runs ending below 1e-6 and failed runs (full batch), and
the one-step spectral change on Les Miserables (results/mechanism.json; the columns without a measurement show the
bound [1 - rho, 1 + rho] of thm:main-step in grey). Every decimal number, the endpoints of the spectral ranges
included, is padded to the format of its column (results_lib.render), so that decimal points line up in each column.
Writes figures/output/tables/ablation_rows.tex and prints the numbers behind it."""
import os, json, math, collections
from results_lib import DATA, NA, LEFT, MINUS, Num, num, change, frac, left_cone, tex_rows, col_format, render
import minibatch_lib as MB
import runstore as RS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SD = RS.table_dir()
VARIANTS = ['kadam_d', 'ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9']
RHO = {'kadam_d': 0.5, 'ours_e': 0.5, 'kadam_rho0.25': 0.25, 'kadam_rho0.9': 0.9, 'kadam_rho1e9': None}
TEACH = [('lesmis', 'sgm4'), ('karate', 'sgm4'), ('grid20', 'sgm4'), ('ieee300', 'sgm4'), ('knn10', 'pos4'), ('lesmis', 'pos4')]
GFF = ['cifar10', 'svhn']
PROB = [r"Les Mis.\ (s)", r"Karate (s)", r"Grid (s)", r"IEEE 300 (s)", r"10-NN (p)", r"Les Mis.\ (p)", r"CIFAR-10", r"SVHN"]
LRS = ['0.001', '0.003', '0.01', '0.03', '0.1', '0.3', '1.0', '3.0', '10.0', '30.0', '100.0']   # the common grid
MB_LRS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]          # the minibatch grid
FLOOR = 1e-14                                      # machine precision of the suboptimality
TOL_LOG, TOL_NLL = 1.0, 0.01                       # shading: one decade, 0.01 nats per pixel
NCOL = 1 + len(VARIANTS)


def files(kind, prob, meth):
    """result files of one variant on one problem over the step-size grid (None: not run)"""
    out = []
    for lr in LRS:
        if kind == 't':
            g, t = prob
            cand = [os.path.join(DATA, 'ablation_grid', 'runs', f'teach_{g}_{t}_kl_{meth}_lr{lr}.json'),
                    os.path.join(DATA, 'teacher_grid', 'runs', f'{g}_{t}_kl_{meth}_lr{lr}.json')]
        else:
            cand = [os.path.join(DATA, 'ablation_grid', 'runs', f'gmrf_{prob}_p16_r3.0_{meth}_lr{lr}.json'),
                    os.path.join(DATA, 'gff_grid', 'runs', f'gmrf_{prob}_p16_r3.0_{meth}_lr{lr}.json')]
        out.append(next((c for c in cand if RS.exists(c)), None))
    return out


def run_value(kind, f):
    """(selection key, reported value, failed, left the cone) of one run: planted models select and report the
    final suboptimality; image patches select by the final training NLL and report the test NLL"""
    d = RS.load(f)
    c = d.get('curve') or []
    if d.get('diverged') or not c or not math.isfinite(c[-1]['train']):
        return float('inf'), float('inf'), True, left_cone(d)
    fin = c[-1]
    if kind == 't':
        v = max(fin['train'] - d.get('fstar_teacher', 0.0), 0.0)
        return v, v, False, False
    return fin['train'], fin['test'], False, False


def fail_cell(left):
    """cell of a variant that failed at every step size: 'left K' when all its runs left the cone"""
    return LEFT if left else r'\failval{failed}'


def lg(v):
    return math.log10(max(v, FLOOR))


def planted_cells(vals, left):
    """Ours: log10 of the final suboptimality ('<-14' at machine precision); others: change of it, a bound when
    exactly one of the two is at machine precision. left[i]: every run of variant i left the cone (failed cells).
    Numbers are results_lib.Num cells, aligned on the decimal point over the whole column by tex_rows"""
    ref = vals[0]
    if not math.isfinite(ref):
        return [fail_cell(left[0])] + [NA] * (len(vals) - 1)
    cells = [Num(lg(FLOOR), 0, rel='<') if ref < FLOOR else Num(lg(ref), 1)]
    for v, lf in zip(vals[1:], left[1:]):
        if not math.isfinite(v):
            cells.append(fail_cell(lf))
            continue
        bound = '>' if (ref < FLOOR <= v) else ('<' if (v < FLOOR <= ref) else '')
        cells.append(change(lg(v) - lg(ref), 1, TOL_LOG, bound))
    return cells


def nll_cells(vals, left):
    """Ours: test NLL; others: change of it, with the three decimals of the Ours column (so that a change below the
    shading threshold of 0.01 nats never prints as 0.01). left: as in planted_cells"""
    ref = vals[0]
    if not math.isfinite(ref):
        return [fail_cell(left[0])] + [NA] * (len(vals) - 1)
    return [Num(ref, 3)] + [fail_cell(lf) if not math.isfinite(v) else change(v - ref, 3, TOL_NLL)
                            for v, lf in zip(vals[1:], left[1:])]


def minibatch_values():
    """test NLL of the selected run (lowest final training NLL on the full training set) of every variant on SVHN,
    r = 3, with minibatch gradients, and whether every failed run of the variant left the cone; (None, None) unless
    the grids of all variants are complete"""
    runs, best = MB.load()
    key = ('svhn', 3.0)
    if key not in runs or any(any(lr not in runs[key].get(m, {}) for lr in MB_LRS) for m in VARIANTS):
        have = {m: sorted(runs.get(key, {}).get(m, {})) for m in VARIANTS}
        print('SVHN minibatch ablation incomplete, row left out:', have)
        return None, None
    vals = [float('inf') if best[key][m]['failed'] else best[key][m]['test'] for m in VARIANTS]
    left = []
    for m, v in zip(VARIANTS, vals):
        bad = [r for r in runs[key][m].values() if r['failed']]
        ex = [left_cone(RS.load(r['file'])) for r in bad]
        left.append(bool(bad) and all(ex))
        print(f'SVHN minibatch {m}: ' + ('every step size failed' if not math.isfinite(v) else
                                         f'selected eta={best[key][m]["lr"]:g}, test NLL {v:.4f}') +
              f'; failed {len(bad)}/{len(runs[key][m])}, of which left the cone {sum(ex)} '
              f'(status OutsideCone: {sum("OutsideCone" in r["status"] for r in bad)}, the others by the Cholesky '
              f'test of their final weights)')
    return vals, left


def interval(lo, hi, fmt=None, grey=False):
    """the eigenvalue range [lo, hi] as two stacked lines; grey: a bound of the theory, not a measurement. Endpoints
    of 0.01 to 10 have two decimals; when both fit the column format fmt (results_lib.col_format of the data rows)
    they are padded to it, so that their decimal points line up with the numbers above; otherwise (e.g. 8·10^-5 and
    135) the two lines are centred like the other cells that are not plain decimals"""
    def plain(x):
        if x >= 0.01:
            return Num(x, 2) if x < 10 else Num(x, 0)
        return None                                  # scientific notation

    def sci_text(x):
        e = math.floor(math.log10(x))
        return f'{x / 10 ** e:.0f}$\\cdot$10\\textsuperscript{{{MINUS}{-e}}}'
    ends = [plain(lo), plain(hi)]
    try:
        if fmt is None or None in ends:
            raise ValueError
        txt = [render(n, fmt) for n in ends]
    except ValueError:
        txt = [num(x, 2 if x < 10 else 0) if n is not None else sci_text(x) for x, n in zip((lo, hi), ends)]
    s = r'\begin{tabular}[c]{@{}c@{}}' + txt[0] + r'\\' + txt[1] + r'\end{tabular}'
    return r'\textcolor{black!45}{' + s + '}' if grey else s


def spectral_cells(fmts):
    """one-step spectral change on Les Miserables (signed planted model): range of the eigenvalues of
    L(w_t)^+ L(w_{t+1}) over all steps of the runs with eta in {1, 3, 10} (results/mechanism.json, kadam_d and
    kadam_rho1e9); the trust-radius variants without measurements show the bound [1 - rho, 1 + rho]. fmts: the
    column formats of the data rows, one per variant"""
    sp = RS.load(os.path.join(DATA, 'mechanism.json')).get('spectral', {})
    cells = []
    for m, fmt in zip(VARIANTS, fmts):
        meas = [v for k, v in sp.items() if k.rsplit('_lr', 1)[0] == m]
        if meas:
            lo, hi = min(v[0] for v in meas), max(v[1] for v in meas)
            print(f'spectral change {m}: measured [{lo:.4g}, {hi:.4g}] over', sorted(k for k in sp if k.startswith(m + '_lr')))
            cells.append(interval(lo, hi, fmt))
        elif RHO[m] is not None:
            cells.append(interval(1 - RHO[m], 1 + RHO[m], fmt, grey=True))
        else:
            cells.append(NA)
    return cells


def main():
    probs = [('t', p) for p in TEACH] + [('g', d) for d in GFF]
    best = {}; fails = collections.Counter(); runs = collections.Counter(); missing = []
    good_t = collections.Counter(); runs_t = collections.Counter(); exits = collections.Counter()
    left = {}
    for kind, prob in probs:
        for meth in VARIANTS:
            vals = []; lefts = []
            for lr, f in zip(LRS, files(kind, prob, meth)):
                if f is None:
                    missing.append((prob, meth, lr)); continue
                sel, v, failed, lc = run_value(kind, f)
                runs[meth] += 1; fails[meth] += failed; exits[meth] += lc
                if kind == 't':
                    runs_t[meth] += 1; good_t[meth] += bool((not failed) and v < 1e-6)
                if failed:
                    lefts.append(lc)
                else:
                    vals.append((sel, v, float(lr)))
            best[(prob, meth)] = min(vals) if vals else (float('inf'), float('inf'), None)
            left[(prob, meth)] = bool(lefts) and all(lefts)

    rows = [r'\rowcolor{groupbg}\multicolumn{' + str(NCOL) + r'}{l}{\textit{Planted models: $\log_{10}$ final '
            r'suboptimality}}\\']
    for (kind, prob), pname in zip(probs, PROB):
        if kind == 'g' and prob == GFF[0]:
            rows.append(r'\rowcolor{groupbg}\multicolumn{' + str(NCOL) + r'}{l}{\textit{Image patches, '
                        r'16$\times$16, $r={}$3: test NLL}}\\')
        vals = [best[(prob, m)][1] for m in VARIANTS]
        lf = [left[(prob, m)] for m in VARIANTS]
        rows.append([pname] + (planted_cells(vals, lf) if kind == 't' else nll_cells(vals, lf)))
        print(pname, {m: (best[(prob, m)][2], best[(prob, m)][1]) for m in VARIANTS})
    mb, mb_left = minibatch_values()
    if mb is not None:
        rows.append(['SVHN, minibatch'] + nll_cells(mb, mb_left))
    rows.append(r'\midrule')
    # planted runs only (the image runs have no suboptimality); 'Failed runs' counts every full-batch run
    rows.append([r'Runs below 10\textsuperscript{' + MINUS + '6}'] + [frac(good_t[m], runs_t[m]) for m in VARIANTS])
    rows.append(['Failed runs'] + [frac(fails[m], runs[m], fail=True) for m in VARIANTS])
    # numbers aligned on the decimal point over whole columns; the endpoints of the spectral ranges use the same
    # column formats (a nested two-line cell is not seen by tex_rows)
    lists = [r for r in rows if isinstance(r, list)]
    fmts = [col_format([r[j] for r in lists if j < len(r)]) for j in range(NCOL)]
    rows.append([r'\begin{tabular}[c]{@{}l@{}}Spectral min\\Spectral max\end{tabular}'] + spectral_cells(fmts[1:]))
    rows = tex_rows(rows, fmts)
    open(os.path.join(SD, 'ablation_rows.tex'), 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    print('planted runs below 1e-6', dict(good_t), 'of', dict(runs_t), '; failed', dict(fails), 'of', dict(runs),
          '; failed runs whose weights left the cone', dict(exits))
    if missing:
        print('MISSING', len(missing), missing[:6])


if __name__ == '__main__':
    main()
