"""Compact image-patch table of the main text (tab:gff): test NLL on 16x16 patches with radius 3, one row per method
(full names), one column per data set, for exact gradients (2000 iterations) and minibatches (2000 epochs). The
rows are the methods that run in both regimes (results_lib.MB_COLS); L-BFGS, which needs exact objective values, is
quoted in the caption, and main() prints the values that the caption quotes. The records are those of the full
tables (make_results_tex.py: tab:gff-all; make_minibatch_tex.py: tab:gff-mb), so every number here also appears,
with three decimals, in the appendix. Two decimals; bold: the printed best of the column, unless every signed-weight
method ties (results_lib.ties); red: every step size failed, the value at the last evaluation before the failure.
Writes analysis/output/tables/gff_main_rows.tex."""
import os
import minibatch_lib as M
from results_lib import load_gff, ties, Num, NA, tex_rows, MB_COLS, is_ok
from make_results_tex import gff_record
from make_minibatch_tex import selected, complete
import runstore as RS

SD = RS.table_dir()
DATASETS = ['cifar10', 'svhn']
NAMES = {'nonneg': 'Best nonnegative', 'adam': 'Adam', 'adam_bt': 'Adam + backtracking', 'lbfgs_bt': 'L-BFGS',
         'kadam_d': r'\our{}', 'ours_ng': r'\our{}-N'}
DEC = 2
COLS = MB_COLS          # the methods that run with exact gradients and with minibatches


def exact_records(cols=COLS):
    G = load_gff()
    return [{c: gff_record(G[(ds, 16, 3.0)], c) for c in cols} for ds in DATASETS]


def minibatch_records():
    runs, best = M.load()
    out = []
    for ds in DATASETS:
        key = (ds, 3.0)
        assert complete(runs, key, 'kadam_d'), key
        nn = [selected(runs, best, key, m) for m in ('logadam', 'adam_clamp')]
        ok = [r for r in nn if is_ok(r)]
        rec = {'nonneg': min(ok, key=lambda r: r['train']) if ok else None}
        for m in ('adam', 'adam_bt', 'kadam_d', 'ours_ng'):
            rec[m] = selected(runs, best, key, m)
        out.append(rec)
    return out


def column(recs):
    """cells of one column (one data set and regime), in the row order COLS; a method that failed at every step
    size: in red, its test NLL at the last evaluation before the failure, never bold"""
    bad = [isinstance(recs.get(c), dict) and bool(recs[c].get('failed')) for c in COLS]
    vals = [r['test'] if isinstance(r, dict) else None for r in (recs.get(c) for c in COLS)]
    flags = ties([None if b else v for v, b in zip(vals, bad)], 0.0, key=lambda v: round(v, DEC),
                 signed=[c != 'nonneg' for c in COLS], failed=bad)
    return [NA if v is None else Num(v, DEC, bold=f and not b, fail=b) for v, f, b in zip(vals, flags, bad)]


def caption_values():
    """the test NLL of L-BFGS with exact gradients, which the caption of tab:gff quotes (two decimals)"""
    for ds, r in zip(DATASETS, exact_records(('lbfgs_bt',))):
        v = r['lbfgs_bt']['test'] if is_ok(r['lbfgs_bt']) else None
        print(f'caption of tab:gff: L-BFGS on {ds}:', 'failed' if v is None else f'{v:.{DEC}f}')


def main():
    cols = [column(r) for r in exact_records() + minibatch_records()]
    rows = []
    for i, c in enumerate(COLS):
        pre = r'\rowcolor{oursbg}' if c in ('kadam_d', 'ours_ng') else ''
        rows.append([pre + NAMES[c]] + [col[i] for col in cols])
    lines = tex_rows(rows)
    open(os.path.join(SD, 'gff_main_rows.tex'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    caption_values()


if __name__ == '__main__':
    main()
