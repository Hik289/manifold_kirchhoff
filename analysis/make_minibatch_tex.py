"""Tables and macros of the stochastic-gradient (minibatch) wave of Gaussian free fields.
Writes analysis/output/tables/mb_grid_rows.tex   (appendix: test NLL of every method at every step size),
       analysis/output/tables/mb_block_rows.tex  (appendix: test-NLL block of tab:gff-mb),
       analysis/output/tables/mb_inp_rows.tex    (appendix: inpainting block of tab:gff-mb),
       analysis/output/tables/mb_ablation_rows.tex (appendix: ablations on SVHN, r=3),
       analysis/output/tables/mb_macros.tex      (numbers quoted in the text).
Step size of every method: the one with the lowest final training NLL on the full training set. A method that
failed at every step size shows, in red, the values at the last evaluation before the failure (minibatch_lib).
All 210 runs of the wave are complete (six problems x five first-order methods x six step sizes, Ohm-N at
its one step size, and the four ablation variants on SVHN, r = 3). As a safeguard against a partial fetch, the block
of tab:gff-mb reports a method only if its step-size grid is complete (missing cells '--'), and the appendix grids
bold the selected step size of complete grids only. Cells use the helpers of results_lib (text-mode numbers, one
alignment rule over whole columns, one tie rule); the macros quoted in running text use results_lib.mnum (math mode,
like the decimals of the text)."""
import os, math
import minibatch_lib as M
from results_lib import (NA, Num, num, mnum, auto_dec, tex_rows, gff_cells, gff_config, gff_split, MB_COLS, MB_FMT,
                         failed_record, is_ok)
import runstore as RS

HERE = os.path.dirname(os.path.abspath(__file__))
SD = RS.table_dir()
BENCH = RS.load(os.path.join(RS.DATA, 'bench_cost.json'))           # time per step (bench_cost.py)
PROBLEMS = [('cifar10', 2.0), ('cifar10', 3.0), ('svhn', 2.0), ('svhn', 3.0), ('fmnist', 2.0), ('fmnist', 3.0)]
DSNAME = {'cifar10': 'CIFAR-10', 'svhn': 'SVHN', 'fmnist': 'Fashion-MNIST'}
LRS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
NG_LR = 2.0                       # Ohm-N: the Fisher-scoring step size
TEXNAME = {'adam': 'Adam', 'adam_clamp': 'Adam + clamping', 'adam_bt': 'Adam + backtracking',
           'logadam': 'Adam on log-weights', 'kadam_d': r'\our{}', 'ours_ng': r'\our{}-N'}
ABLNAME = {'kadam_d': r'\our{}', 'ours_e': 'Edge-unit moments',
           'kadam_rho0.25': r'$\rho=0.25$', 'kadam_rho0.9': r'$\rho=0.9$',
           'kadam_rho1e9': 'No trust region'}


def complete(runs, key, meth):
    """the step-size grid of meth on problem key is finished"""
    row = runs.get(key, {}).get(meth, {})
    return all(lr in row for lr in ([NG_LR] if meth == 'ours_ng' else LRS))


def selected(runs, best, key, meth):
    """the run of a complete grid selected by the final training NLL; if every step size failed, the failed_record
    of the values at the last evaluation of the step size selected by the training NLL there; None if the grid is
    not complete"""
    if not complete(runs, key, meth):
        return None
    r = best[key][meth]
    return failed_record(r['last_test'], r['last_inpaint_random'], r['last_train']) if r['failed'] else r


def grid_dec(x):
    """decimals of a test NLL in the appendix grids: two below 10, none above (the main-text table keeps three)"""
    return 2 if abs(x) < 9.995 else 0


def run_cell(r, sel):
    """cell of one run of a step-size grid: its test NLL (Num, grid_dec decimals), bold if it is the selected run
    sel; a failed run: in red, its test NLL at the last evaluation before the failure; NA if the run is missing or
    failed before its first evaluation"""
    if r is None:
        return NA
    if r['failed']:
        v = r.get('last_test')
        return Num(v, grid_dec(v), fail=True) if v is not None and math.isfinite(v) else NA
    return Num(r['test'], grid_dec(r['test']), bold=r is sel)


def plain_nll(x):
    """a test NLL in running text (macros): three decimals below 10, one below 100, none above"""
    return mnum(x, auto_dec(x))


def grid_rows(runs, best):
    """tab:mb-grid: one block per problem; the numbers of each step-size column line up over all blocks
    (results_lib.tex_rows)"""
    rows = []
    for key in PROBLEMS:
        if key not in runs:
            continue
        ds, rad = key
        rows.append(r'\rowcolor{groupbg}\multicolumn{8}{l}{\textbf{' + DSNAME[ds] + r'}, 16$\times$16, $r={}$' + f'{rad:g}' + r'} \\')
        for meth in M.METHODS:
            row = runs[key].get(meth)
            if not row:
                continue
            nf = sum(1 for q in row.values() if q['failed'])
            pre = r'\rowcolor{oursbg}' if meth in ('kadam_d', 'ours_ng') else ''
            if meth == 'ours_ng':
                r = row.get(NG_LR)
                t = (r'\failval{' + num(r['last_test'], 2) + '}' if r['failed'] else num(r['test'], 2)) if r else NA
                rows.append(pre + TEXNAME[meth] + r' & \multicolumn{6}{c}{' + t +
                            r' at the Fisher-scoring step size $\eta=2$}' + f' & {nf}/{len(row)}' + r' \\')
                continue
            sel = best[key][meth] if complete(runs, key, meth) else None
            rows.append([pre + TEXNAME[meth]] + [run_cell(row.get(lr), sel) for lr in LRS] + [f'{nf}/{len(row)}'])
    lines = tex_rows(rows)
    open(os.path.join(SD, 'mb_grid_rows.tex'), 'w').write('\n'.join(lines) + '\n')
    return lines


def block_rows(runs, best):
    """Rows of tab:gff-mb (results_lib.MB_COLS; L-BFGS is not run: its line search needs exact objective values):
    test NLL and inpainting error of w>=0 (the better of the complete grids of Adam on log-weights and with clamping),
    Adam, Adam+bt, Ohm, Ohm-N, in the fixed column formats results_lib.MB_FMT. A problem appears
    once the grid of Ohm is complete."""
    rows = []
    last = None
    for key in PROBLEMS:
        if not complete(runs, key, 'kadam_d'):
            continue
        ds, rad = key
        nn = [selected(runs, best, key, m) for m in ('logadam', 'adam_clamp')]
        ok = [r for r in nn if is_ok(r)]
        fl = [r for r in nn if isinstance(r, dict) and r.get('failed')]
        recs = {'nonneg': min(ok, key=lambda r: r['train']) if ok else (min(fl, key=lambda r: r['train']) if fl
                                                                         else None)}
        for m in ('adam', 'adam_bt', 'kadam_d', 'ours_ng'):
            recs[m] = selected(runs, best, key, m)
        name = dict(DSNAME, fmnist='F-MNIST')[ds] if ds != last else ''
        last = ds
        rows.append([name, gff_config(16, rad)] + gff_cells(recs, MB_COLS))
    lines = tex_rows(rows, MB_FMT)
    nll, inp = gff_split(lines, MB_COLS)       # the test-NLL and the inpainting block of tab:gff-mb
    open(os.path.join(SD, 'mb_block_rows.tex'), 'w').write('\n'.join(nll) + '\n')
    open(os.path.join(SD, 'mb_inp_rows.tex'), 'w').write('\n'.join(inp) + '\n')
    return lines


def nonneg_radius_check(runs, best):
    """The caption of tab:gff says that the nonnegative fits put zero weight on every edge that r = 3 adds to r = 2,
    so that the two radii coincide for w>=0 (make_results_tex.nonneg_radius_check checks the exact-gradient block):
    for the w>=0 column of the minibatch block, the largest |w_e| of the selected r = 3 fit on the added edges, and
    its test NLL and inpainting error next to those of r = 2."""
    import json
    out = []
    for ds in ('cifar10', 'svhn', 'fmnist'):
        sel = {}
        for rad in (2.0, 3.0):
            nn = [selected(runs, best, (ds, rad), m) for m in ('logadam', 'adam_clamp')]
            ok = [r for r in nn if is_ok(r)]
            sel[rad] = min(ok, key=lambda r: r['train']) if ok else None
        if sel[2.0] is None or sel[3.0] is None:
            continue
        d2, d3 = RS.load(sel[2.0]['file']), RS.load(sel[3.0]['file'])
        e2 = {tuple(e) for e in d2['edges']}
        added = [i for i, e in enumerate(d3['edges']) if tuple(e) not in e2]
        wmax = max(abs(d3['w_final'][i]) for i in added)
        out.append((ds, sel[3.0]['method'], len(added), wmax, sel[2.0], sel[3.0]))
    return out


def ablation_rows(runs, best):
    """tab:mb-ablation: the ablation variants on SVHN, r = 3, at every step size"""
    key = ('svhn', 3.0)
    rows = []
    if key in runs:
        for meth in M.ABL:
            row = runs[key].get(meth)
            if not row:
                continue
            sel = best[key][meth] if complete(runs, key, meth) else None
            pre = r'\rowcolor{oursbg}' if meth == 'kadam_d' else ''
            rows.append([pre + ABLNAME[meth]] + [run_cell(row.get(lr), sel) for lr in LRS])
    lines = tex_rows(rows) if rows else []
    open(os.path.join(SD, 'mb_ablation_rows.tex'), 'w').write('\n'.join(lines) + '\n')
    return lines


def macros(runs, best):
    """Numbers quoted in the text (names and meanings unchanged; every finished run counts; decimals in math mode by
    results_lib.mnum, like the decimals of the running text)."""
    out = {}
    nfail = {m: 0 for m in M.METHODS}; nrun = {m: 0 for m in M.METHODS}
    spread = {}
    for key in PROBLEMS:
        for m in M.METHODS:
            row = runs.get(key, {}).get(m, {})
            nrun[m] += len(row)
            nfail[m] += sum(1 for r in row.values() if r['failed'])
        row = runs.get(key, {}).get('kadam_d', {})
        ok = [r['test'] for r in row.values() if not r['failed']]
        if ok:
            spread[key] = max(ok) - min(ok)
    out['MbRuns'] = nrun['kadam_d']
    out['MbFailAdam'] = nfail['adam']; out['MbRunsAdam'] = nrun['adam']
    out['MbFailClamp'] = nfail['adam_clamp']; out['MbFailLog'] = nfail['logadam']
    out['MbFailBt'] = nfail['adam_bt']; out['MbFailOurs'] = nfail['kadam_d']
    out['MbOursSpread'] = mnum(max(spread.values()), 3) if spread else '?'
    # gains at the selected step size against the best Adam-type baseline (test NLL)
    for key in PROBLEMS:
        if key not in best:
            continue
        b = best[key]
        base = [b[m] for m in M.BASE if m in b and not b[m]['failed']]
        tag = {'cifar10': 'Cifar', 'svhn': 'Svhn', 'fmnist': 'Fmnist'}[key[0]] + ('Two' if key[1] == 2.0 else 'Three')
        if base:
            bb = min(base, key=lambda r: r['train'])
            for m, t in (('kadam_d', 'Ours'), ('ours_ng', 'OursN')):
                if m in b and not b[m]['failed']:
                    out[f'MbGain{t}{tag}'] = mnum(bb['test'] - b[m]['test'], 3)
                    if bb.get('inpaint_random') and b[m].get('inpaint_random'):
                        out[f'MbInpRel{t}{tag}'] = num(100 * (1 - b[m]['inpaint_random'] / bb['inpaint_random']), 0)
        # epochs that Ohm (-N) needs to reach the final test NLL of the best baseline
        if base:
            tgt = bb['test']
            out[f'MbEpochsBase{tag}'] = next((q['epoch'] for q in bb['curve'] if q['test'] <= tgt + 1e-4), 2000)
            for m, t in (('kadam_d', 'Ours'), ('ours_ng', 'OursN')):
                if m in b and not b[m]['failed']:
                    ep = next((q['epoch'] for q in b[m]['curve'] if q['test'] <= tgt + 1e-4), None)
                    out[f'MbEpochs{t}{tag}'] = ep if ep is not None else 'never'
            # the same in time, with the time per step of the cost table (bench_cost.py: one full-batch step on the
            # 16 x 16 pixel graph with r = 3): time of Ohm (-N) to the best baseline's final test NLL over the
            # baseline's own, in percent and as a ratio. The minibatch average that every method adds to a step is left
            # out, so for Ohm, whose step costs more, the true fraction is lower still
            ms = BENCH.get('patch16_r%d' % key[1], {}).get('ms', {})
            bm = next(m for m in M.BASE if b.get(m) is bb)
            for m, t in (('kadam_d', 'Ours'), ('ours_ng', 'OursN')):
                ep = out.get(f'MbEpochs{t}{tag}')
                if isinstance(ep, int) and ms.get(m) and ms.get(bm):
                    q = ep * ms[m] / (out[f'MbEpochsBase{tag}'] * ms[bm])
                    out[f'MbTimePct{t}{tag}'] = '%.0f' % (100 * q)
                    out[f'MbTimeRatio{t}{tag}'] = '%.1f' % q
        # worst test NLL over the step-size grid (robustness)
        for m, t in (('adam_bt', 'Bt'), ('kadam_d', 'Ours')):
            row = runs[key].get(m, {})
            ok = [r['test'] for r in row.values() if not r['failed']]
            if ok:
                out[f'MbWorst{t}{tag}'] = plain_nll(max(ok))
    lines = [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in out.items()]
    open(os.path.join(SD, 'mb_macros.tex'), 'w').write('\n'.join(lines) + '\n')
    return out


def main():
    runs, best = M.load()
    for f in (grid_rows, block_rows, ablation_rows):
        rows = f(runs, best)
        print(f'--- {f.__name__}'); print('\n'.join(rows))
    print('--- macros'); print(macros(runs, best))
    for key in PROBLEMS:
        print('complete grids', key, [m for m in M.METHODS + M.ABL[1:] if complete(runs, key, m)])
    for ds, m, n_added, wmax, r2, r3 in nonneg_radius_check(runs, best):
        print(f'minibatch r=3 {ds}: w>=0 is {m}, {n_added} edges added by r=3, largest |w_e| on them {wmax:.1e}; '
              f'test NLL r=2 {r2["test"]:.6f}, r=3 {r3["test"]:.6f}; inpainting r=2 {100 * r2["inpaint_random"]:.4f}%, '
              f'r=3 {100 * r3["inpaint_random"]:.4f}%')
        if wmax > 1e-3:
            print('  WARNING: the caption of tab:gff says the nonnegative fits put zero weight on these edges')
    # caption of tab:gff: Ohm-N against the best test NLL of each row of the minibatch block (exact values)
    for key in PROBLEMS:
        sel = {m: selected(runs, best, key, m) for m in M.METHODS}
        tests = [r['test'] for r in sel.values() if is_ok(r)]
        if is_ok(sel['ours_ng']) and tests:
            print('minibatch', key, f"Ohm-N test NLL minus the best of the row: {sel['ours_ng']['test'] - min(tests):.5f}")


if __name__ == '__main__':
    main()
