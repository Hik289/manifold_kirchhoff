"""Print the main result tables of the paper from the compact results in results/.

The tables are produced by the table scripts of the paper (analysis/make_results_tex.py, make_minibatch_tex.py,
make_ablation.py, make_appendix_tables.py), which write LaTeX rows to analysis/output/tables; this script runs them
and prints their rows as plain-text or Markdown tables:

  gff        image patches (tab:gff-all, tab:gff-mb): test NLL (nats per pixel) and inpainting error (%), exact and
             minibatch gradients
  robust     planted models (tab:robust): failed runs and runs below a suboptimality of 1e-6 over the step-size grid
  teacher    planted models (tab:teacher-all): final suboptimality of every method at its best step size
  ablation   ablations of Ohm (tab:ablation)

usage: python scripts/summarize_results.py [--markdown] [--tables DIR] [--only gff robust teacher ablation]
  --markdown   Markdown tables between <<<NAME>>> and <<<end>>> markers (used for the README)
  --tables     read existing *_rows.tex files from DIR instead of generating them from results/
"""
import argparse
import contextlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
SUP = str.maketrans('0123456789-', '\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b')
GFF_METHODS = ['Nonneg.', 'Adam', 'Adam + bt', 'L-BFGS', 'Ohm', 'Ohm-N']
TEACHER_METHODS = ['Adam', 'Adam + clamp', 'Adam + bt', 'log-Adam', 'L-BFGS', 'Newton', 'Ohm',
                   'Ohm-N']
DS_LONG = {'F-MNIST': 'Fashion-MNIST'}                     # row labels of the one-column tables of the paper
MODEL = {'Real line susceptances': 'real', 'Positive planted weights': 'positive', 'Signed planted weights': 'signed'}
ABLATION_COLS = ['Ohm (\u03c1 = 0.5)', 'moments in edge units', '\u03c1 = 0.25', '\u03c1 = 0.9',
                 'no trust region']


def generate():
    """run the table scripts of the paper on results/ (their printed output is discarded); returns the folder"""
    sys.path.insert(0, os.path.join(REPO, 'analysis'))
    import runstore as RS
    import make_results_tex
    import make_minibatch_tex
    import make_ablation
    import make_appendix_tables
    with contextlib.redirect_stdout(io.StringIO()):
        for mod in (make_results_tex, make_minibatch_tex, make_ablation, make_appendix_tables):
            mod.main()
    return RS.table_dir()


def _braced(s, i):
    """index after the brace group that opens at s[i] == '{'"""
    depth = 0
    for k in range(i, len(s)):
        depth += {'{': 1, '}': -1}.get(s[k], 0)
        if depth == 0:
            return k + 1
    raise ValueError(s)


def _replace_cmd(s, cmd, f):
    """replace every \\cmd{X} by f(X) (X may contain braces)"""
    key = '\\' + cmd + '{'
    while key in s:
        i = s.index(key)
        j = _braced(s, i + len(key) - 1)
        s = s[:i] + f(s[i + len(key):j - 1]) + s[j:]
    return s


SUB = str.maketrans('0123456789', '\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089')
NUMERIC = re.compile('[-+<>0-9.\u00b7\u00d7\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u207b]+')


def _tabular(s):
    """\\begin{tabular}[pos]{spec} a \\\\ b \\end{tabular} -> a, b separated by NUL (joined in plain)"""
    key = '\\begin{tabular}'
    while key in s:
        i = s.index(key)
        j = i + len(key)
        if s[j] == '[':
            j = s.index(']', j) + 1
        j = _braced(s, j)
        k = s.index('\\end{tabular}', j)
        s = s[:i] + '\x00'.join(p.strip() for p in s[j:k].split('\\\\')) + s[k + len('\\end{tabular}'):]
    return s


def plain(cell, md):
    """a LaTeX table cell of the paper as plain text (md: Markdown emphasis for bold and italic)"""
    s = cell.strip()
    s = re.sub(r'\\(rowcolor|cellcolor)\{[^}]*\}(\[[^]]*\]\[[^]]*\])?', '', s)
    s = s.replace('\\midrule', '')
    s = _tabular(s)
    s = re.sub(r'\\multicolumn\{\d+\}\{(?:[^{}]|\{\})*\}\{', '{', s)       # column spec may hold @{}
    s = _replace_cmd(s, 'phantom', lambda x: '')
    s = _replace_cmd(s, 'llap', lambda x: x)
    s = s.replace('$\\log_{10}$', 'log10')
    s = _replace_cmd(s, 'textsuperscript', lambda x: x.replace('\\textminus', '-').translate(SUP))
    s = _replace_cmd(s, 'textcolor{black!45}', lambda x: x)
    s = _replace_cmd(s, 'best', lambda x: f'**{x}**' if md else x)
    s = _replace_cmd(s, 'textbf', lambda x: f'**{x}**' if md else x)
    s = _replace_cmd(s, 'textit', lambda x: f'*{x}*' if md else x)
    # a number in red is the value of a run that failed, at its last evaluation: shown as a cross (failed), as before
    # such values were shown; red words and counts ('left K', '37/88') stay as they are
    s = _replace_cmd(s, 'failval', lambda x: '\u00d7' if NUMERIC.fullmatch(x.replace('\\textminus', '-')) else x)
    s = re.sub(r'_\{(\d+)\}', lambda m: m.group(1).translate(SUB), s)
    for a, b in (('\\times', '\u00d7'), ('\\cdot', '\u00b7'), ('\\Kc', 'K'), ('\\ge', '\u2265'),
                 ('\\textminus', '-'), ('\\our{}', 'Ohm'), ('\\%', '%'), ('--', '\u2013'),
                 ("\\'e", '\u00e9'), ('\\ ', ' '), ('{}', ''), ('$', '')):
        s = s.replace(a, b)
    s = s.strip('{}')
    if '\x00' in s:
        parts = [p.strip() for p in s.split('\x00')]
        if len(parts) == 2 and parts[0].endswith(' min') and parts[1] == parts[0][:-4] + ' max':
            s = parts[0][:-4] + ' range'                  # 'Spectral min' over 'Spectral max'
        else:
            s = ('\u2013' if all(NUMERIC.fullmatch(p) for p in parts) else ' ').join(parts)
    return re.sub(r'\s+', ' ', s).strip()


def rows_of(path):
    """the rows of a *_rows.tex file as lists of LaTeX cells (group rows and rules are kept as one cell)"""
    out = []
    for line in re.split(r'\\\\\s*\n', open(path).read()):
        line = line.replace('\\midrule', '').strip().rstrip('\\').strip()
        if line:
            out.append(re.split(r'(?<!\\)&', line))
    return out


def table(head, rows, md, align=None):
    if md:
        al = align or ([':--'] + ['--:'] * (len(head) - 1))
        lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(al) + '|']
        lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
        return '\n'.join(lines)
    w = [max(len(str(r[k])) for r in [head] + rows) for k in range(len(head))]
    return '\n'.join('  '.join(str(c).ljust(w[k]) if k == 0 else str(c).rjust(w[k]) for k, c in enumerate(r))
                     for r in [head] + rows)


def gff_tables(tables, md):
    """two tables (test NLL, inpainting error), each with the exact-gradient block (tab:gff-all) and the minibatch
    block (tab:gff-mb, which has no L-BFGS column: a dash); the test NLL rows are those of the test-NLL blocks, the
    inpainting rows those of the inpainting blocks"""
    out = {}
    blocks = ('exact gradients, 2000 iterations', 'minibatches of 4000 patches, 2000 epochs')
    files = {'GFF_NLL': ('gff_table_rows.tex', 'mb_block_rows.tex'),
             'GFF_INPAINT': ('gff_inp_rows.tex', 'mb_inp_rows.tex')}
    for name, fnames in files.items():
        rows = []
        for title, fname in zip(blocks, fnames):
            path = os.path.join(tables, fname)
            if not os.path.exists(path):
                continue
            data = ''
            for cells in rows_of(path):
                data = plain(cells[0], md) or data
                patch, radius = plain(cells[1], md).split(',')           # patch p x p and radius r -> 'p, r'
                config = patch.split('\u00d7')[0].strip() + ', ' + radius.replace('r=', '').strip()
                vals = [plain(c, md) for c in cells[2:]]
                if len(vals) == len(GFF_METHODS) - 1:                     # minibatches: L-BFGS not run
                    vals.insert(GFF_METHODS.index('L-BFGS'), '\u2013')
                rows.append([DS_LONG.get(data, data), title, config] + vals)
        head = ['Data', 'Gradients', 'p, r'] + GFF_METHODS
        out[name] = table(head, rows, md, align=[':--', ':--', ':--'] + ['--:'] * 6)
    return out


def robust_table(tables, md):
    rows = [[plain(c, md) for c in cells] for cells in rows_of(os.path.join(tables, 'teacher_robust_rows.tex'))]
    for r in rows:
        if r[0] == 'Ohm':
            r[0] = '**Ohm (ours)**' if md else 'Ohm (ours)'
    return {'ROBUST': table(['Method', 'Failed', 'Below 10\u207b\u2076'], rows, md)}    # 176 runs each


def _floor(v):
    """'0' (zero to machine precision in the tables of the paper) as the bound '<10^-14' that it stands for"""
    return {'0': '<10\u207b\u00b9\u2074', '**0**': '**<10\u207b\u00b9\u2074**'}.get(v, v)


def teacher_table(tables, md):
    """tab:teacher-all, with the group rows of the table (kind of planted model) turned into a column"""
    rows, model = [], ''
    for cells in rows_of(os.path.join(tables, 'teacher_table_rows.tex')):
        if len(cells) == 1:                                   # group row
            title = plain(cells[0], False)
            model = MODEL.get(title, title)
            continue
        rows.append([plain(cells[0], md), model] + [_floor(plain(c, md)) for c in cells[1:]])
    return {'TEACHER': table(['Graph', 'Model'] + TEACHER_METHODS, rows, md,
                             align=[':--', ':--'] + ['--:'] * len(TEACHER_METHODS))}


def ablation_table(tables, md):
    rows = []
    for cells in rows_of(os.path.join(tables, 'ablation_rows.tex')):
        if len(cells) == 1:                                   # group row
            rows.append([plain(cells[0], md)] + [''] * len(ABLATION_COLS))
        else:
            rows.append([plain(c, md) for c in cells])
    return {'ABLATION': table(['Problem'] + ABLATION_COLS, rows, md)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--markdown', action='store_true')
    ap.add_argument('--tables', default=None, help='folder with existing *_rows.tex files')
    ap.add_argument('--only', nargs='+', default=['gff', 'robust', 'teacher', 'ablation'])
    a = ap.parse_args()
    tables = a.tables or generate()
    out = {}
    makers = {'gff': gff_tables, 'robust': robust_table, 'teacher': teacher_table, 'ablation': ablation_table}
    titles = {'GFF_NLL': 'Image patches: test NLL (nats per pixel), step size selected by the final training NLL',
              'GFF_INPAINT': 'Image patches: inpainting error (%) on a random half of the pixels',
              'ROBUST': 'Planted models: all runs of the Adam-type methods over eleven step sizes (1e-3 to 100)',
              'TEACHER': 'Planted models: final suboptimality at the best of eleven step sizes',
              'ABLATION': 'Ablations of Ohm (final suboptimality / test NLL of every variant at its best step size)'}
    for k in a.only:
        out.update(makers[k](tables, a.markdown))
    for name, text in out.items():
        if a.markdown:
            print(f'<<<{name}>>>\n{text}\n<<<end>>>')
        else:
            print(titles[name])
            print(text)
            print()


if __name__ == '__main__':
    main()
