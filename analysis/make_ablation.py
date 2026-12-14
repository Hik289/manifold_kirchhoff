"""Ablation table (tab:ablation): frame moments against moments in edge units, the trust radius, no trust region.
Every variant uses the best of the common step-size grid (10^-3 ... 100, eleven step sizes) by the final training
objective. Every column shows the value of its variant (planted models: the final suboptimality in scientific
notation, '0' at machine precision; image patches: the test NLL); the variants other than Ohm (rho = 0.5) are shaded
when they are worse or better than Ohm by at least one decade or 0.01 nats. A variant that fails at every step size
shows 'left K' when every one of its runs left the cone (results_lib.left_cone), 'failed' otherwise (neither occurs
with exact gradients). Row 'SVHN, minibatch': the minibatch grids (minibatch_lib, six step sizes, lowest final
training NLL on the full training set); a variant that fails at every step size shows, in red, its test NLL at the
last evaluation before the failure (the step size with the lowest training NLL there). The row is left out unless the
grids of all variants are complete. Summary rows: failed runs (full batch) and the one-step spectral change on Les
Miserables (results/mechanism.json; the columns without a measurement show the bound [1 - rho, 1 + rho] of
thm:main-step in grey). Decimal numbers line up on the decimal point in each column (results_lib.tex_rows).
Writes analysis/output/tables/ablation_rows.tex and prints the numbers behind it."""
import os, json, math, collections
from results_lib import DATA, NA, LEFT, MINUS, Num, num, frac, left_cone, tex_rows, col_format, sci
import minibatch_lib as MB
import runstore as RS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SD = RS.table_dir()
VARIANTS = ['kadam_d', 'ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9']
RHO = {'kadam_d': 0.5, 'ours_e': 0.5, 'kadam_rho0.25': 0.25, 'kadam_rho0.9': 0.9, 'kadam_rho1e9': None}
TEACH = [('lesmis', 'sgm4'), ('karate', 'sgm4'), ('grid20', 'sgm4'), ('ieee300', 'sgm4'), ('knn10', 'pos4'), ('lesmis', 'pos4')]
GFF = ['cifar10', 'svhn']
PROB = [r"Les Mis\'erables", r"Karate club", r"Grid 20$\times$20", r"IEEE 300-bus", r"10-NN graph", r"Les Mis\'erables",
        r"CIFAR-10", r"SVHN"]
# group header rows, before the row of the given index of PROB
GROUP = {0: r'Signed planted models: final suboptimality',
         4: r'Positive planted models: final suboptimality',
         6: r'Image patches, 16$\times$16, $r={}$3: test NLL'}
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


def shade(tag):
    return r'\cellcolor{' + tag + '}' if tag else ''


def planted_cells(vals, left):
    """final suboptimality of every variant in scientific notation (results_lib.sci; '0' at machine precision); the
    other variants are shaded when they are worse (better) than ours by at least one decade. left[i]: every run of
    variant i left the cone (failed cells)"""
    ref = vals[0]
    cells = []
    for i, (v, lf) in enumerate(zip(vals, left)):
        if not math.isfinite(v):
            cells.append(fail_cell(lf))
            continue
        tag = ''
        if i > 0 and math.isfinite(ref):
            d = lg(v) - lg(ref)
            tag = 'worsebg' if d >= TOL_LOG - 1e-9 else ('betterbg' if d <= -TOL_LOG + 1e-9 else '')
        cells.append(shade(tag) + ('0' if v < FLOOR else sci(v, pad=True)))
    return cells


def nll_cells(vals, left, failed=None):
    """test NLL of every variant with three decimals; the other variants are shaded when they are worse (better) than
    ours by at least 0.01 nats. left: as in planted_cells; failed[i]: variant i failed at every step size and vals[i]
    is its test NLL at the last evaluation before the failure (red, not shaded)"""
    ref = vals[0]
    cells = []
    for i, (v, lf) in enumerate(zip(vals, left)):
        if failed and failed[i] and math.isfinite(v):
            cells.append(Num(v, 3, fail=True))
            continue
        if not math.isfinite(v):
            cells.append(fail_cell(lf))
            continue
        tag = ''
        if i > 0 and math.isfinite(ref):
            d = round(v - ref, 3)
            tag = 'worsebg' if d >= TOL_NLL - 1e-9 else ('betterbg' if d <= -TOL_NLL + 1e-9 else '')
        cells.append(Num(v, 3, pre=shade(tag)))
    return cells


def minibatch_values():
    """test NLL of the selected run (lowest final training NLL on the full training set) of every variant on SVHN,
    r = 3, with minibatch gradients (a variant that failed at every step size: the test NLL at the last evaluation
    before the failure), whether every failed run of the variant left the cone, and whether the variant failed at
    every step size; (None, None, None) unless the grids of all variants are complete"""
    runs, best = MB.load()
    key = ('svhn', 3.0)
    if key not in runs or any(any(lr not in runs[key].get(m, {}) for lr in MB_LRS) for m in VARIANTS):
        have = {m: sorted(runs.get(key, {}).get(m, {})) for m in VARIANTS}
        print('SVHN minibatch ablation incomplete, row left out:', have)
        return None, None, None
    failed = [bool(best[key][m]['failed']) for m in VARIANTS]
    vals = [best[key][m]['last_test'] if f else best[key][m]['test'] for m, f in zip(VARIANTS, failed)]
    left = []
    for m, v in zip(VARIANTS, vals):
        bad = [r for r in runs[key][m].values() if r['failed']]
        ex = [left_cone(RS.load(r['file'])) for r in bad]
        left.append(bool(bad) and all(ex))
        print(f'SVHN minibatch {m}: ' + (f'every step size failed; eta={best[key][m]["lr"]:g} has the lowest training '
                                          f'NLL at its last evaluation (epoch {best[key][m]["last_epoch"]}), test NLL '
                                          f'there {v:.4f}' if failed[VARIANTS.index(m)] else
                                          f'selected eta={best[key][m]["lr"]:g}, test NLL {v:.4f}') +
              f'; failed {len(bad)}/{len(runs[key][m])}, of which left the cone {sum(ex)} '
              f'(status OutsideCone: {sum("OutsideCone" in r["status"] for r in bad)}, the others by the Cholesky '
              f'test of their final weights)')
    return vals, left, failed


def interval(lo, hi, fmt=None, grey=False):
    """the eigenvalue range [lo, hi] on one line; grey: a bound of the theory, not a measurement. Endpoints of 0.01 to
    10 have two decimals, larger ones none, smaller ones are written as d·10^-k"""
    def txt(x):
        if x >= 0.01:
            return num(x, 2 if x < 10 else 0)
        e = math.floor(math.log10(x))
        return f'{x / 10 ** e:.0f}$\\cdot$10\\textsuperscript{{{MINUS}{-e}}}'
    s = '[' + txt(lo) + ', ' + txt(hi) + ']'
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

    rows = []
    for i, ((kind, prob), pname) in enumerate(zip(probs, PROB)):
        if i in GROUP:
            rows.append(r'\rowcolor{groupbg}\multicolumn{' + str(NCOL) + r'}{l}{\textit{' + GROUP[i] + r'}}\\')
        vals = [best[(prob, m)][1] for m in VARIANTS]
        lf = [left[(prob, m)] for m in VARIANTS]
        rows.append([pname] + (planted_cells(vals, lf) if kind == 't' else nll_cells(vals, lf)))
        print(pname, {m: (best[(prob, m)][2], best[(prob, m)][1]) for m in VARIANTS})
    mb, mb_left, mb_failed = minibatch_values()
    if mb is not None:
        rows.append(['SVHN, minibatch'] + nll_cells(mb, mb_left, mb_failed))
    rows.append(r'\midrule')
    # planted runs only (the image runs have no suboptimality); 'Failed runs' counts every full-batch run
    rows.append(['Failed runs'] + [frac(fails[m], runs[m], fail=True) for m in VARIANTS])
    # numbers aligned on the decimal point over whole columns; the endpoints of the spectral ranges use the same
    # column formats (a nested two-line cell is not seen by tex_rows)
    lists = [r for r in rows if isinstance(r, list)]
    fmts = [col_format([r[j] for r in lists if j < len(r)]) for j in range(NCOL)]
    rows.append(['Eigenvalue range'] + spectral_cells(fmts[1:]))
    rows = tex_rows(rows, fmts)
    open(os.path.join(SD, 'ablation_rows.tex'), 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    print('planted runs below 1e-6', dict(good_t), 'of', dict(runs_t), '; failed', dict(fails), 'of', dict(runs),
          '; failed runs whose weights left the cone', dict(exits))
    if missing:
        print('MISSING', len(missing), missing[:6])


if __name__ == '__main__':
    main()
