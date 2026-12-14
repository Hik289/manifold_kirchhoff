"""Generate LaTeX macros and table rows from the results (results/, read through runstore.py).
Writes analysis/output/tables/results_macros.tex (numbers quoted in the text), gff_table_rows.tex and gff_inp_rows.tex
(the test-NLL and inpainting blocks of tab:gff-all, exact gradients), teacher_table_rows.tex (tab:teacher-all) and
teacher_robust_rows.tex (tab:robust). Cells are formatted by the helpers of results_lib (text-mode numbers with a
typographic minus, padded so that decimal points line up, one tie rule for bold)."""
import os, math, glob, json
from results_lib import (load_teacher, load_gff, rel_gain, BASELINES, DATA, SIGNED, NA, LEFT, sci, sci_key, ties,
                         bold, gff_cells, gff_config, gff_split, count_pct, mnum, tex_rows, _ph, _fin, GFF_COLS,
                         GFF_FMT, failed_record)
import runstore as RS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SD = RS.table_dir()
DS_NAME = {'cifar10': 'CIFAR-10', 'svhn': 'SVHN', 'fmnist': 'Fashion-MNIST', 'mnist': 'MNIST'}
TABLE_DS = dict(DS_NAME, fmnist='F-MNIST')     # row labels of the image-patch tables tab:gff-all, tab:gff-mb
# row labels: digits in text mode like the cells (graph symbols such as K_30 stay in math)
GRAPH_NAME = {'ieee57': 'IEEE 57-bus', 'ieee118': 'IEEE 118-bus', 'ieee300': 'IEEE 300-bus', 'lesmis': r"Les Mis\'erables",
              'karate': 'Karate club', 'grid20': 'Grid 20$\\times$20', 'knn10': '10-NN graph', 'complete30': '$K_{30}$',
              'barbell15': 'Barbell 2$\\times K_{15}$'}
TEACHER_NAME = {'real': 'real', 'pos4': 'positive', 'sgm4': 'signed'}
GFF_ORDER = [('cifar10', 16, 2.0), ('cifar10', 16, 3.0), ('cifar10', 32, 2.0), ('svhn', 16, 2.0), ('svhn', 16, 3.0),
             ('svhn', 32, 2.0), ('fmnist', 16, 2.0), ('fmnist', 16, 3.0)]


def teacher_tables(T):
    """tab:teacher-all (GFF objective): final suboptimality, one group of rows per kind of planted model, bold
    within the printed best (values below 1e-14 tie at machine precision), no bold when every signed-weight method
    ties."""
    order_g = ['ieee57', 'ieee118', 'ieee300', 'lesmis', 'karate', 'grid20', 'knn10', 'complete30', 'barbell15']
    groups = [('real', 'Real line susceptances'), ('pos4', 'Positive planted weights'),
              ('sgm4', 'Signed planted weights')]
    meths = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'lbfgs_bt', 'newton_bt', 'kadam_d', 'ours_ng']
    rows = []
    for t, title in groups:
        block = []
        for g in order_g:
            row = T.get((g, t, 'kl'))
            if not row:
                continue
            vals = [max(row[m]['obj'], 0.0) if (m in row and not row[m]['diverged']) else None for m in meths]
            flags = ties(vals, 0.0, key=sci_key, signed=[m in SIGNED for m in meths])
            cells = []
            for m, v, f in zip(meths, vals, flags):
                if m not in row:
                    cells.append(NA)
                elif row[m]['diverged']:
                    cells.append(LEFT if 'OutsideCone' in row[m]['status'] else r'\failval{diverged}')
                elif not math.isfinite(v):
                    cells.append(NA)
                else:
                    cells.append(bold(sci(v, pad=True), f))
            block.append(f"{GRAPH_NAME.get(g, g)} & " + ' & '.join(cells) + r' \\')
        if block:
            rows.append(r'\rowcolor{groupbg}\multicolumn{%d}{@{}l}{\textit{%s}}\\' % (1 + len(meths), title))
            rows += block
    open(os.path.join(SD, 'teacher_table_rows.tex'), 'w').write('\n'.join(rows) + '\n')


def robustness(macros):
    """tab:robust and the macros \\Fail*, \\Good*, \\RunsPerMethod: every run of the step-size grid of the
    first-order methods on the teacher problems (GFF objective)."""
    FO = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d']
    tot = {m: 0 for m in FO}; fail = {m: 0 for m in FO}; good = {m: 0 for m in FO}
    for f in RS.glob(os.path.join(DATA, 'teacher_grid', 'runs', '*_kl_*.json')):
        d = RS.load(f); m = d['config']['method']
        if m not in tot:
            continue
        fin = d.get('final') or {}; tr = fin.get('train'); fs = d.get('fstar_teacher')
        ok = (not d.get('diverged')) and tr is not None and math.isfinite(tr)
        tot[m] += 1; fail[m] += (not ok); good[m] += bool(ok and tr - fs < 1e-6)
    for m, key in zip(FO, ['Adam', 'Clamp', 'Bt', 'Log', 'Ours']):
        macros.append(f'\\newcommand{{\\Fail{key}}}{{{round(100 * fail[m] / max(tot[m], 1))}}}')
        macros.append(f'\\newcommand{{\\Good{key}}}{{{good[m]}}}')
    macros.append(f'\\newcommand{{\\RunsPerMethod}}{{{tot["kadam_d"]}}}')

    def pad(k, w):      # right-aligned integers in a centred column
        return _ph('0' * max(0, w - len(str(k)))) + str(k)
    rows = []
    for m, name in zip(FO, ['Adam', 'Adam + clamping', 'Adam + backtracking', 'Adam on log-weights', r'\our{}']):
        pre = r'\rowcolor{oursbg}' if m == 'kadam_d' else ''
        rows.append(f'{pre}{name} & {count_pct(fail[m], tot[m])} & {pad(good[m], 2)} \\\\')   # of tot[m] runs each
    open(os.path.join(SD, 'teacher_robust_rows.tex'), 'w').write('\n'.join(rows) + '\n')


def gff_record(row, col):
    """record of one column of tab:gff-all: None (not run), the run selected by the final training NLL, or, when
    every step size failed, the failed_record of the last evaluation before the failure (test NLL only); 'nonneg' is
    the better (by training NLL) of Adam on log-weights and with clamping."""
    def rec(r):
        return failed_record(r['test']) if r['diverged'] else r
    if col == 'nonneg':
        have = [m for m in ('logadam', 'adam_clamp') if m in row]
        ok = [row[m] for m in have if not row[m]['diverged']]
        return min(ok, key=lambda r: r['train']) if ok else (rec(row[have[0]]) if have else None)
    if col not in row:
        return None
    return rec(row[col])


PATCHES = os.path.join(os.environ.get('KIRCH_DATA') or os.path.join(ROOT, 'data'), 'cache',
                       'patches_{}_{}_20000_10000.npz')   # training patches ($KIRCH_DATA, else data/)


def kkt_added_edges(ds, p, d3, added):
    """KKT conditions of a nonnegative fit (convex problem: they certify the global optimum over w >= 0). The NLL
    per patch is (<w, e_hat> - log det'L(w)) / 2 + const, its gradient (e_hat_e - R_e(w)) / 2, so the fit is optimal
    iff e_hat_e = R_e on the edges with w_e > 0 and e_hat_e >= R_e on the edges with w_e = 0 (e_hat_e: mean squared
    difference of the two pixels over the training patches, normalized as in experiments/run_gmrf.py; R_e: effective
    resistance at the fit). Returns (min of e_hat_e / R_e over the added edges, min of it over all zero-weight edges,
    max of |e_hat_e / R_e - 1| over the positive edges, number of positive edges, the recomputed final training NLL
    per pixel), or None when the patches are not cached locally."""
    f = PATCHES.format(ds, p)
    if not os.path.exists(f):
        return None
    import numpy as np
    X = np.load(f)['Ptr'].astype(np.float64)
    X = X / np.sqrt((X ** 2).mean())
    n = p * p
    src, dst = np.array([e[0] for e in d3['edges']]), np.array([e[1] for e in d3['edges']])
    w = np.array(d3['w_final'], dtype=np.float64)
    ehat = ((X[:, src] - X[:, dst]) ** 2).mean(0)
    L = np.zeros((n, n))
    np.add.at(L, (src, dst), -w); np.add.at(L, (dst, src), -w); np.add.at(L, (src, src), w); np.add.at(L, (dst, dst), w)
    M = np.linalg.inv(L + 1.0 / n)                       # (L + 11^T/n)^{-1}
    R = M[src, src] + M[dst, dst] - 2 * M[src, dst]
    nll = (0.5 * ((w * ehat).sum() - np.linalg.slogdet(L + 1.0 / n)[1]) + 0.5 * (n - 1) * math.log(2 * math.pi)) / n
    ratio = ehat / R
    pos = w > 1e-3                                       # weights are stored with six decimals
    return (float(ratio[added].min()), float(ratio[~pos].min()), float(np.abs(ratio[pos] - 1).max()), int(pos.sum()),
            float(nll))


def nonneg_radius_check(G):
    """The nonnegative fits of r = 3 put zero weight on every edge that r = 3 adds to r = 2, so the two radii give
    the same fit (the caption of tab:gff states it): largest |w_e| on those edges for the selected run of both
    nonnegative methods, the final training NLL of r = 2 and r = 3, and the KKT check of kkt_added_edges."""
    out = []
    for (ds, p, r) in GFF_ORDER:
        if r != 3.0 or (ds, p, 2.0) not in G:
            continue
        for m in ('adam_clamp', 'logadam'):
            if m not in G[(ds, p, 3.0)] or m not in G[(ds, p, 2.0)]:
                continue
            r3, r2 = G[(ds, p, 3.0)][m], G[(ds, p, 2.0)][m]
            d3 = RS.load(r3['file']); d2 = RS.load(r2['file'])
            e2 = {tuple(e) for e in d2.get('edges', [])}
            added = [i for i, e in enumerate(d3.get('edges', [])) if tuple(e) not in e2]
            if added:
                wmax = max(abs(d3['w_final'][i]) for i in added)
                out.append((ds, m, len(added), wmax, r2['train'], r3['train'], kkt_added_edges(ds, p, d3, added)))
    return out


def main():
    macros = []
    teacher_tables(load_teacher())
    robustness(macros)
    # ---------------- image patches, exact gradients (tab:gff-all)
    G = load_gff()
    rows = []; gnl = []; inp = []; last = None
    for key in GFF_ORDER:
        if key not in G:
            continue
        ds, p, r = key
        row = G[key]
        recs = {c: gff_record(row, c) for c in GFF_COLS}
        name = TABLE_DS[ds] if ds != last else ''
        last = ds
        rows.append([name, gff_config(p, r)] + gff_cells(recs))
        # numbers for the text: test NLL of Ohm(-N) against the best Adam-type baseline
        vals = {m: row[m]['test'] for m in row if row[m]['test'] is not None and math.isfinite(row[m]['test'])
                and not row[m]['diverged']}
        best_base = min((vals[m] for m in BASELINES if m in vals), default=float('nan'))
        gnl.append((ds, p, r, vals.get('kadam_d', float('nan')) - best_base, vals.get('ours_ng', float('nan')) - best_base))
        ib = min((row[m]['inpaint_random'] for m in BASELINES if m in row and row[m]['inpaint_random'] is not None
                  and not row[m]['diverged']), default=float('nan'))
        io = row.get('kadam_d', {}).get('inpaint_random') or float('nan')
        ion = row.get('ours_ng', {}).get('inpaint_random') or float('nan')
        inp.append((ds, p, r, rel_gain(io, ib), rel_gain(ion, ib)))
    rows = tex_rows(rows, GFF_FMT)          # the fixed column formats shared with the minibatch block
    nll_rows, inp_rows = gff_split(rows)    # the test-NLL and the inpainting block of tab:gff-all
    open(os.path.join(SD, 'gff_table_rows.tex'), 'w').write('\n'.join(nll_rows) + '\n')
    open(os.path.join(SD, 'gff_inp_rows.tex'), 'w').write('\n'.join(inp_rows) + '\n')
    dense = [x for x in gnl if math.isfinite(x[3])]
    if dense:
        macros.append(f'\\newcommand{{\\GffBestDelta}}{{{mnum(-min(x[3] for x in dense), 2)}}}')
        macros.append(f'\\newcommand{{\\GffBestDeltaN}}{{{mnum(-min(x[4] for x in dense if math.isfinite(x[4])), 2)}}}')
    open(os.path.join(SD, 'results_macros.tex'), 'w').write('\n'.join(macros) + '\n')
    print('\n'.join(rows))
    print('\n'.join(macros))
    for x in gnl:
        print('test NLL minus best Adam-type baseline (Ohm, -N)', x)
    for x in inp:
        print('inpainting, relative reduction against the best Adam-type baseline (%)', x)
    for ds, m, n_added, wmax, tr2, tr3, kkt in nonneg_radius_check(G):
        print(f'r=3 {ds} {m}: {n_added} edges added by r=3, largest |w_e| on them {wmax:.1e}; '
              f'final training NLL r=2 {tr2:.6f}, r=3 {tr3:.6f}' +
              (f'; KKT: min e_hat_e/R_e on the added edges {kkt[0]:.4f} and on all zero-weight edges {kkt[1]:.4f} '
               f'(>= 1: zero weight is optimal), max |e_hat_e/R_e - 1| on the {kkt[3]} positive edges {kkt[2]:.1e}; '
               f'NLL recomputed from the cached patches {kkt[4]:.6f}' if kkt else
               '; KKT not checked (training patches not cached)'))
        if wmax > 1e-3 or (kkt and kkt[0] < 1):
            print('  WARNING: the caption of tab:gff says the nonnegative fits put zero weight on these edges')
    # caption of tab:gff: Ohm-N against the best test NLL of the row (all columns, exact values)
    for key in GFF_ORDER:
        if key in G and 'ours_ng' in G[key] and not G[key]['ours_ng']['diverged']:
            tests = [G[key][m]['test'] for m in G[key] if not G[key][m]['diverged'] and _fin(G[key][m]['test'])]
            print('exact gradients', key, f"Ohm-N test NLL minus the best of the row: "
                  f"{G[key]['ours_ng']['test'] - min(tests):.5f}")


if __name__ == '__main__':
    main()
