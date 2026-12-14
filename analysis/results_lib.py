"""Shared loaders for the run records (read from results/ through runstore.py)."""
import json, os, glob, collections, math
import runstore as RS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = RS.DATA                      # results/ (see runstore.py)

BASELINES = ['adam', 'adam_bt', 'logadam', 'adam_clamp']
OURS = ['kadam_d', 'ours_ng']


def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def load_teacher(exps=('teacher_grid', 'final_teacher', 'second', 'scoring')):
    """dict[(graph, teacher, task)][method] = best run (by final training objective) with curve.
    Union of the runs of all experiment folders; the step-size grid is the union of their grids."""
    out = collections.defaultdict(dict)
    for exp in exps:
        for f in RS.glob(os.path.join(DATA, exp, 'runs', '*.json')):
            name = os.path.basename(f)[:-5]
            if name.startswith('gmrf_') or '_lr' not in name:
                continue                      # image runs, and the constant-step Fisher-scoring check (ours_ng3n)
            d = RS.load(f)
            g, t, task, rest = name.split('_', 3)
            meth, lr = rest.rsplit('_lr', 1)
            if meth in ('ours_ng', 'kadam_s'):
                continue                      # superseded variants (ours_ng3 is the analysed trust radius 1/3)
            if meth == 'ours_ng3':
                meth = 'ours_ng'
            if meth.endswith('_e16'):
                meth = meth[:-4]              # baselines: Adam's epsilon tuned in {1e-8, 1e-16} (ours uses 1e-16)
            fin = d.get('final') or {}
            fs = d.get('fstar_teacher')
            tr = fin.get('train')
            obj = (tr - fs) if (_fin(tr) and fs is not None) else tr
            rec = dict(file=f, method=meth, lr=float(lr), obj=obj if _fin(obj) and not d.get('diverged') else float('inf'),
                       test=fin.get('test'), werr=fin.get('werr'), thompson=fin.get('thompson'), status=d.get('status', ''),
                       diverged=d.get('diverged', False), curve=d.get('curve', []), fstar=fs, seconds=d.get('seconds'),
                       n=d.get('n'), m=d.get('m'), teacher_info=d.get('teacher_info'))
            # runs that reach machine precision (gap below 1e-14) are tied; among them the fastest is kept
            c = rec['curve']
            rec['hit'] = next((q['epoch'] for q in c if fs is not None and q['train'] - fs < 1e-14), float('inf'))
            rec['key'] = (max(rec['obj'], 1e-14), rec['hit'])
            key = (g, t, task)
            cur = out[key].get(meth)
            if cur is None or rec['key'] < cur['key']:
                out[key][meth] = rec
    return out


def load_gff(exps=('gff_grid', 'second', 'final_gff_grid', 'final_gff', 'lbfgs32')):
    """dict[(dataset, patch, radius)][method] = best run (by final training NLL).
    Folders are read in order and a (configuration, method, step size) seen earlier is not read again, so the local
    16x16 grid runs take precedence over the earlier remote runs of the same configuration. lbfgs32: the local L-BFGS
    runs on 32x32 patches (CPU, the settings of the 16x16 L-BFGS runs in 'second')."""
    out = collections.defaultdict(dict)
    seen = set()
    for exp in exps:
        for f in sorted(RS.glob(os.path.join(DATA, exp, 'runs', 'gmrf_*.json'))):
            name = os.path.basename(f)[:-5]
            _, ds, p, r, rest = name.split('_', 4)
            meth, lr = rest.rsplit('_lr', 1)
            if meth == 'ours_ng':
                continue
            if meth == 'ours_ng3':
                meth = 'ours_ng'
            key = (ds, int(p[1:]), float(r[1:]))
            if exp not in ('gff_grid', 'second') and key[1] == 16 and meth != 'ours_ng':
                continue                      # first-order 16x16 runs come from the common local grid
            if key[1] == 32 and meth != 'ours_ng' and float(lr) < 0.01:
                continue                      # the 32x32 grid is {0.01, ..., 3} for every first-order method
            if (key, meth, lr) in seen:
                continue
            seen.add((key, meth, lr))
            d = RS.load(f)
            c = d.get('curve', [])
            fin = c[-1] if c else {}
            tr = fin.get('train')
            ok = _fin(tr) and not d.get('diverged', False)
            rec = dict(method=meth, lr=float(lr), train=tr if ok else float('inf'), test=fin.get('test'),
                       neg=fin.get('neg'), curve=c, status=d.get('status', ''), diverged=d.get('diverged', False),
                       inpaint_random=d.get('inpaint_random'), inpaint_block=d.get('inpaint_block'),
                       seconds=d.get('seconds'), m=d.get('m'), n=d.get('n'), file=f)
            cur = out[key].get(meth)
            if cur is None or rec['train'] < cur['train']:
                out[key][meth] = rec
    return out


def rel_gain(ours, best_base):
    """relative reduction (%) of a lower-is-better quantity."""
    if not (_fin(ours) and _fin(best_base)) or best_base == 0:
        return float('nan')
    return 100.0 * (best_base - ours) / abs(best_base)


# ---------------------------------------------------------------------------------------------------------------
# Table cells: one number format, one alignment rule, one tie rule and one change format for every generated table
# (make_results_tex.py, make_minibatch_tex.py, make_ablation.py).
# Numbers are set in text mode, so that they use the digits of the text font (Times), with the typographic minus
# \textminus (TS1 encoding, part of the LaTeX kernel since 2020; the paper loads times, whose TS1 shapes exist).
# Alignment rule (Num, align): a number is built as [bound][sign][integer digits].[decimals]; in every column of a
# table, each number is padded with phantoms to the column's format, i.e. a bound slot if any number of the column is
# a bound, a sign slot if any is signed, the most integer digits and the most decimals of the column. Missing integer
# digits are padded between the bound and the sign (so that the sign stays next to the digits), missing decimals
# after the number, and adjacent phantoms are merged into one (one \phantom per gap, never '\phantom{0}\phantom{-}').
# All numbers of a centred column then have the same width and the decimal point at the same place. The format is
# computed over the whole column of the table (all of its blocks, never per block); tab:gff, whose two blocks come
# from two scripts, uses the fixed format GFF_FMT; a two-line cell (the spectral ranges of tab:ablation) pads both
# lines to the format of its column. Cells that are not plain decimals (failure marks, '--', counts k/n right-aligned
# on the slash, scientific values) are centred on their own. In Times the digits, '+' and \textminus have fixed widths
# (0.5 em, 0.564 em), and bold digits have the widths of regular ones, so bold cells line up too. Scientific values
# (sci) line up on the 10 of the exponent. Macros quoted in running text use mnum instead: the text sets its decimals
# in math mode ($0.002$).
MINUS = r'\textminus'
NA = '--'                                   # not applicable or not run
FAIL = r'\failval{$\times$}'                # every step size left the cone (narrow columns; defined in the caption)
LEFT = r'\failval{left $\Kc$}'              # the same, spelled out where the column is wide enough
SIGNED = ('adam', 'adam_bt', 'lbfgs_bt', 'newton_bt', 'kadam_d', 'ours_ng')   # methods on signed weights


def left_cone(d):
    """A failed run (its JSON record d) left the Kirchhoff cone: the status says so, or the saved final weights are
    finite and fail the Cholesky test of L(w) + 11^T/n that the training scripts use. (The image-patch scripts report
    such a step as a non-finite loss, since their NLL is +inf outside the cone.)"""
    if 'OutsideCone' in d.get('status', ''):
        return True
    if 'left_cone' in d:          # compact results: the flag computed from the run file by collect_results.py
        return d['left_cone']
    w, e, n = d.get('w_final'), d.get('edges'), d.get('n')
    if w is None or e is None or n is None:
        return False
    import numpy as np
    w = np.asarray(w, dtype=np.float64)
    if not np.isfinite(w).all():
        return False
    e = np.asarray(e)
    L = np.zeros((n, n))
    np.add.at(L, (e[:, 0], e[:, 1]), -w); np.add.at(L, (e[:, 1], e[:, 0]), -w)
    np.add.at(L, (e[:, 0], e[:, 0]), w); np.add.at(L, (e[:, 1], e[:, 1]), w)
    try:
        np.linalg.cholesky(L + 1.0 / n)
        return False
    except np.linalg.LinAlgError:
        return True


def _ph(s):
    return r'\phantom{' + s + '}' if s else ''


class Num:
    """A number of a table cell before alignment: x with `dec` decimals; plus: '+' before positive values (changes);
    rel: '<' or '>' before it (a bound); bold: \\best; pre: put before the cell (a \\cellcolor); fail: set in red
    (\\failval), the value of a failed run at its last evaluation. Zero after rounding is unsigned. Rendered by align
    (or render with a column format)."""
    def __init__(self, x, dec, plus=False, rel='', bold=False, pre='', fail=False):
        s = f'{abs(x):.{dec}f}'
        self.sign = '' if float(s) == 0 else ('-' if x < 0 else ('+' if plus else ''))
        self.ip, _, self.fp = s.partition('.')
        self.rel, self.bold, self.pre, self.fail = rel, bold, pre, fail


def col_format(cells):
    """Format (bound slot, sign slot, integer digits, decimals) of the numbers (Num) among cells; None if none."""
    ns = [c for c in cells if isinstance(c, Num)]
    if not ns:
        return None
    return (any(n.rel for n in ns), any(n.sign for n in ns), max(len(n.ip) for n in ns), max(len(n.fp) for n in ns))


def render(n, fmt):
    """The text of n padded to the column format fmt: phantoms for a missing bound, sign, integer digits (between
    the bound and the sign, so that the sign stays next to the digits) and decimals; adjacent phantoms are merged"""
    rel, sign, ip, fp = fmt
    if (n.rel and not rel) or (n.sign and not sign) or len(n.ip) > ip or len(n.fp) > fp:
        raise ValueError(f'number {n.rel}{n.sign}{n.ip}.{n.fp} does not fit the column format {fmt}')
    parts = []                                    # (text, visible)
    if rel:
        parts.append(('$' + n.rel + '$', True) if n.rel else ('$<$', False))
    parts.append(('0' * (ip - len(n.ip)), False))
    if sign:
        parts.append(({'-': MINUS, '+': '+'}[n.sign], True) if n.sign else (MINUS, False))
    parts.append((n.ip + ('.' + n.fp if n.fp else ''), True))
    if fp > len(n.fp):
        parts.append((('' if n.fp else '.') + '0' * (fp - len(n.fp)), False))
    s, hidden = '', ''
    for text, visible in parts:
        if visible:
            s += _ph(hidden) + text
            hidden = ''
        else:
            hidden += text
    body = bold(s + _ph(hidden), n.bold)
    return n.pre + (r'\failval{' + body + '}' if n.fail else body)


def align(rows, fmts=None):
    """rows: lists of cells (str, or Num). Every Num of column j is rendered with fmts[j], by default the format of
    the whole column (col_format over all rows), so that the decimal points of a centred column line up. Returns the
    rows as lists of str."""
    ncol = max(len(r) for r in rows)
    if fmts is None:
        fmts = [col_format([r[j] for r in rows if j < len(r)]) for j in range(ncol)]
    return [[render(c, fmts[j]) if isinstance(c, Num) else c for j, c in enumerate(r)] for r in rows]


def tex_rows(rows, fmts=None):
    """LaTeX lines of a table body: rows are raw lines (str, e.g. group headers) or lists of cells, which are
    aligned column by column over all list rows (align) and joined with ' & '."""
    lists = align([r for r in rows if isinstance(r, list)], fmts) if any(isinstance(r, list) for r in rows) else []
    it = iter(lists)
    return [r if isinstance(r, str) else ' & '.join(next(it)) + r' \\' for r in rows]


def num(x, dec, plus=False):
    """x with `dec` decimals as text, unpadded (a single number, e.g. in a \\multicolumn or a macro); zero after
    rounding is unsigned"""
    n = Num(x, dec, plus=plus)
    return render(n, (False, bool(n.sign), len(n.ip), len(n.fp)))


def mnum(x, dec):
    """x with `dec` decimals for a macro used in running text, where the paper sets decimal numbers in math mode
    (\\ensuremath, so that the macro works in text and in math); zero after rounding is unsigned"""
    s = f'{x:.{dec}f}'
    return r'\ensuremath{' + (s.lstrip('-') if float(s) == 0 else s) + '}'


def auto_dec(x):
    """decimals of a value that is usually small (a test NLL) but can blow up: three below 10, one below 100, none
    above"""
    return 3 if abs(x) < 9.9995 else (1 if abs(x) < 99.95 else 0)


def sci(x, floor=1e-14, pad=False):
    """Positive x as text in scientific notation with two digits, 6.4·10^−2; below `floor` (machine precision)
    '0', which the captions define as zero to machine precision. pad: the cells of a centred column line up on the
    10: phantoms after the exponent widen it to a sign and two digits (after it, so that 10^0 shows no gap)."""
    def ten(e):
        d = str(abs(e))
        s = (MINUS if e < 0 else '') + d
        if pad:
            s += _ph(('' if e < 0 else MINUS) + '0' * (2 - len(d)))
        return r'10\textsuperscript{' + s + '}'
    if x < floor:
        return '0'                                # zero to machine precision (the caption says so)
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    if m >= 9.95:
        m, e = 1.0, e + 1
    return f'{m:.1f}$\\cdot$' + ten(e)


def sci_key(x, floor=1e-14):
    """The value that sci(x) prints (ties of scientific cells are equal printed values)."""
    return floor if x < floor else float(f'{x:.1e}')


def ties(vals, tol=0.0, key=None, signed=None, failed=None):
    """Bold flags of the cells of one block of a row (lower is better): the cells whose printed value key(v) is
    within tol of the best one. No flags when every signed-weight method of the block (signed[i] true; default all)
    ties, since bold then carries no information; a failed method (failed[i] true) does not tie, a method without a
    value (not applicable or not run) is not counted. vals: floats; None or non-finite for cells without one."""
    shown = [None if (v is None or not math.isfinite(v)) else (key(v) if key else v) for v in vals]
    have = [s for s in shown if s is not None]
    if not have:
        return [False] * len(vals)
    lo = min(have)
    tie = [s is not None and s - lo <= tol + 1e-9 for s in shown]
    sgn = signed if signed is not None else [True] * len(vals)
    bad = failed if failed is not None else [False] * len(vals)
    if all(t for t, g, s, f in zip(tie, sgn, shown, bad) if g and (s is not None or f)):
        return [False] * len(vals)
    return tie


def bold(s, on=True):
    return r'\best{' + s + '}' if on else s


def change(d, dec, thr, bound=''):
    """A change against the reference column (lower is better) as a cell (Num): the signed change with `dec`
    decimals, shaded light red (colour worsebg) when the printed change is at least thr (worse) and light green
    (betterbg) when it is at most -thr (better). bound: '<' or '>' when the change is a bound (machine precision)."""
    r = round(d, dec)
    tag = 'worsebg' if r >= thr - 1e-9 else ('betterbg' if r <= -thr + 1e-9 else '')
    return Num(d, dec, plus=True, rel=bound, pre=(r'\cellcolor{' + tag + '}' if tag else ''))


def frac(k, n, width=2, fail=False):
    """'k/n' with k padded to `width` digits; fail: red (\\failval) when k > 0"""
    s = _ph('0' * max(0, width - len(str(k)))) + f'{k}/{n}'
    return r'\failval{' + s + '}' if (fail and k > 0) else s


def count_pct(k, n, width=3, pct_width=2):
    """'k (p%)', p = 100 k / n rounded, right-aligned in a centred column: the phantom digits go before k and before
    the parenthesis, never inside it"""
    p = str(round(100 * k / max(n, 1)))
    return (_ph('0' * max(0, width - len(str(k)))) + str(k) + ' ' + _ph('0' * max(0, pct_width - len(p))) +
            '(' + p + r'\%)')


# ----- the rows of the image-patch tables: tab:gff-all (exact gradients, rows from make_results_tex.py) and
# tab:gff-mb (minibatches, rows from make_minibatch_tex.py), each with a test-NLL block and an inpainting block
GFF_COLS = ('nonneg', 'adam', 'adam_bt', 'lbfgs_bt', 'kadam_d', 'ours_ng')   # exact gradients
MB_COLS = ('nonneg', 'adam', 'adam_bt', 'kadam_d', 'ours_ng')                # minibatches (L-BFGS needs exact values)
TOL_NLL, TOL_INP = 1e-3, 0.05     # bold: within 0.001 nats per pixel / 0.05 points of the best


def gff_fmt(cols=GFF_COLS):
    """fixed column formats of the rows of an image-patch table (cells of gff_cells): data, p^2 r, then test NLL (a
    sign slot, one integer digit, three decimals) and inpainting error in % (two integer digits, one decimal), so
    that the two blocks of a table, split by gff_split, share the formats of their columns"""
    return [None, None] + [(False, True, 1, 3)] * len(cols) + [(False, False, 2, 1)] * len(cols)


GFF_FMT, MB_FMT = gff_fmt(GFF_COLS), gff_fmt(MB_COLS)


def gff_split(lines, cols=GFF_COLS):
    """Split rendered rows (label, label, test-NLL cells, inpainting cells, one of each per column of cols) into the
    rows of the test-NLL block and of the inpainting block of the table; raw lines are copied to both."""
    nll, inp = [], []
    for ln in lines:
        body = ln[:-len(r' \\')] if ln.endswith(r' \\') else None
        cells = body.split(' & ') if body is not None else None
        if cells is None or len(cells) != 2 + 2 * len(cols):
            nll.append(ln); inp.append(ln); continue
        k = 2 + len(cols)
        nll.append(' & '.join(cells[:k]) + r' \\')
        inp.append(' & '.join(cells[:2] + cells[k:]) + r' \\')
    return nll, inp


def failed_record(test, inpaint_random=None, train=None):
    """the cell record of a method whose every step size failed: the values at the last evaluation before the
    failure of the step size selected by the training NLL there (shown in red by gff_cells)"""
    return dict(failed=True, test=test, inpaint_random=inpaint_random, train=train)


def is_ok(r):
    """a cell record of a run that finished (not None, not failed)"""
    return isinstance(r, dict) and not r.get('failed')


def gff_config(p, r):
    """the 'Patches' column: patch size and radius"""
    return f'{p}$\\times${p}, $r={r:g}$'


def gff_cells(recs, cols=GFF_COLS):
    """The cells of a row of an image-patch table (Num or str), test NLL then inpainting error (%), each in the
    column order cols, from recs[col] = None (not run) or a record with 'test' and 'inpaint_random' (failed_record:
    a method that failed at every step size, its values in red). Bold by ties() on the printed values, never on a
    failed value; signed-weight columns: all but 'nonneg'. Render the rows with tex_rows(rows, gff_fmt(cols))."""
    out = []
    bad = [isinstance(recs.get(c), dict) and bool(recs[c].get('failed')) for c in cols]
    for field, dec, scale, tol in (('test', 3, 1.0, TOL_NLL), ('inpaint_random', 1, 100.0, TOL_INP)):
        vals = []
        for c, b in zip(cols, bad):
            r = recs.get(c)
            v = r.get(field) if isinstance(r, dict) else None
            vals.append(scale * v if _fin(v) else None)
        flags = ties([None if b else v for v, b in zip(vals, bad)], tol, key=lambda v: round(v, dec),
                     signed=[c != 'nonneg' for c in cols], failed=bad)
        for v, f, b in zip(vals, flags, bad):
            out.append(NA if v is None else Num(v, dec, bold=f and not b, fail=b))
    return out
