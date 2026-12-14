"""Print the result tables of the paper from the compact run records in results/.

The table scripts of the paper (analysis/make_results_tex.py, make_minibatch_tex.py, make_gff_main.py,
make_ablation.py, make_appendix_tables.py) write the LaTeX rows of every table to analysis/output/tables; this script
runs them and prints the rows as plain-text tables, or with --markdown as the tables of the README:

  robust     planted models (tab:robust): failed and accurate runs over the eleven step sizes
  gff        image patches: test NLL in nats per pixel (tab:gff, tab:gff-all, tab:gff-mb) and inpainting error in
             percent, with exact and with minibatch gradients
  teacher    planted models (tab:teacher-all): final suboptimality of every method at its best step size
  ablation   ablations of Ohm (tab:ablation)

As in the paper, bold marks the best value of a column (tab:gff) or of a row (the other tables), 0 means zero to
machine precision, and a dagger marks a method that failed at every step size, with its value before the failure
(red in the paper).

usage: python scripts/summarize_results.py [--markdown] [--tables DIR] [--only robust gff teacher ablation]
  --markdown   the tables of the README (Markdown and HTML) between <<<NAME>>> and <<<end>>> markers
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
TEXT, MD, HTML = 'text', 'markdown', 'html'                # output formats of a table cell
MINUS, DAGGER = '\u2212', '\u2020'
OURS = ('Ohm', 'Ohm-N')
GFF_METHODS = ['Nonneg.', 'Adam', 'Adam + bt', 'L-BFGS', 'Ohm', 'Ohm-N']
TEACHER_METHODS = ['Adam', 'Adam + clamp', 'Adam + bt', 'log-Adam', 'L-BFGS', 'Newton', 'Ohm', 'Ohm-N']
DS_LONG = {'F-MNIST': 'Fashion-MNIST'}                     # row labels of the narrow tables of the paper
MODEL = {'Real line susceptances': 'real', 'Positive planted weights': 'positive', 'Signed planted weights': 'signed'}
ABLATION_COLS = ['Ohm (\u03c1 = 0.5)', 'moments in edge units', '\u03c1 = 0.25', '\u03c1 = 0.9',
                 'no trust region']


def generate():
    """run the table scripts of the paper on results/ (their printed output is discarded); returns the folder"""
    sys.path.insert(0, os.path.join(REPO, 'analysis'))
    import runstore as RS
    import make_results_tex
    import make_minibatch_tex
    import make_gff_main
    import make_ablation
    import make_appendix_tables
    with contextlib.redirect_stdout(io.StringIO()):
        for mod in (make_results_tex, make_minibatch_tex, make_gff_main, make_ablation, make_appendix_tables):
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


SUP = str.maketrans('0123456789-', '\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b')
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


def plain(cell, fmt=TEXT):
    """a LaTeX table cell of the paper as plain text, Markdown or HTML"""
    bold, ital = {TEXT: ('{}', '{}'), MD: ('**{}**', '*{}*'), HTML: ('<b>{}</b>', '<i>{}</i>')}[fmt]
    mark = DAGGER if fmt == TEXT else '<sup>' + DAGGER + '</sup>'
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
    s = _replace_cmd(s, 'best', bold.format)
    s = _replace_cmd(s, 'textbf', bold.format)
    s = _replace_cmd(s, 'textit', ital.format)
    # a number in red is the value of a method that failed at every step size, at its last evaluation before the
    # failure: it gets a dagger; red words and counts ('37/88') stay as they are
    s = _replace_cmd(s, 'failval', lambda x: x + mark if NUMERIC.fullmatch(x.replace('\\textminus', '-')) else x)
    s = re.sub(r'_\{(\d+)\}', lambda m: m.group(1).translate(SUB), s)
    for a, b in (('\\times ', '\u00d7'), ('\\times', '\u00d7'), ('\\cdot', '\u00b7'), ('\\Kc', 'K'),
                 ('\\ge', '\u2265'), ('\\textminus', '-' if fmt == TEXT else MINUS), ('\\our{}', 'Ohm'),
                 ('\\%', '%'), ('--', '\u2013'), ("\\'e", '\u00e9'), ('\\ ', ' '), ('{}', ''), ('$', '')):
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


def table(head, rows, fmt, align=None):
    """a Markdown table, or a plain-text table with aligned columns"""
    if fmt != TEXT:
        al = align or ([':--'] + ['--:'] * (len(head) - 1))
        lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(al) + '|']
        lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
        return '\n'.join(lines)
    w = [max(len(str(r[k])) for r in [head] + rows) for k in range(len(head))]
    return '\n'.join('  '.join(str(c).ljust(w[k]) if k == 0 else str(c).rjust(w[k]) for k, c in enumerate(r))
                     for r in [head] + rows)


def html_table(head, body, ncol):
    """an HTML table, which GitHub draws like a Markdown table but with grouped headers: head is a list of header
    rows of (text, colspan, rowspan, align) cells; body a list of rows of (text, align) cells, or of strings for group
    rows across all ncol columns"""
    out = ['<table>', '  <thead>']
    for row in head:
        out.append('    <tr>')
        for text, colspan, rowspan, align in row:
            span = (f' colspan="{colspan}"' if colspan > 1 else '') + (f' rowspan="{rowspan}"' if rowspan > 1 else '')
            out.append(f'      <th{span} align="{align}">{text}</th>')
        out.append('    </tr>')
    out += ['  </thead>', '  <tbody>']
    for row in body:
        if isinstance(row, str):
            out.append(f'    <tr><td colspan="{ncol}"><i>{row}</i></td></tr>')
        else:
            out.append('    <tr>' + ''.join(f'<td align="{a}">{t}</td>' if a != 'left' else f'<td>{t}</td>'
                                            for t, a in row) + '</tr>')
    out += ['  </tbody>', '</table>']
    return '\n'.join(out)


def _ours(name, fmt):
    return {TEXT: name, MD: f'**{name}**', HTML: f'<b>{name}</b>'}[fmt] if name in OURS else name


def robust_table(tables, fmt):
    """tab:robust; the row of Ohm in bold, as it is shaded in the paper"""
    rows = []
    for cells in rows_of(os.path.join(tables, 'teacher_robust_rows.tex')):
        r = [plain(c, fmt) for c in cells]
        rows.append([f'**{c}**' for c in r] if fmt != TEXT and r[0] in OURS else r)
    return {'ROBUST': table(['Method', 'Failed runs', 'Accurate runs'], rows, fmt)}


def gff_main(tables, fmt):
    """tab:gff: test NLL of the 16 x 16 patch models with r = 3, with exact gradients and with minibatches"""
    rows = [(plain(cells[0]), cells[1:]) for cells in rows_of(os.path.join(tables, 'gff_main_rows.tex'))]
    if fmt == TEXT:
        head = ['Method', 'CIFAR-10, exact', 'SVHN, exact', 'CIFAR-10, minibatch', 'SVHN, minibatch']
        return table(head, [[name] + [plain(c) for c in cells] for name, cells in rows], TEXT)
    head = [[('Method', 1, 2, 'left'), ('Exact gradients', 2, 1, 'center'), ('Minibatches', 2, 1, 'center')],
            [('CIFAR-10', 1, 1, 'right'), ('SVHN', 1, 1, 'right')] * 2]
    body = [[(_ours(name, HTML), 'left')] + [(plain(c, HTML), 'right') for c in cells] for name, cells in rows]
    return html_table(head, body, 5)


def gff_block(tables, fname, fmt):
    """tab:gff-all (exact gradients) or tab:gff-mb (minibatches, without L-BFGS), one block of rows: test NLL or
    inpainting error; for the README an HTML table whose header groups the three Adam variants, so that it fits the
    width of a GitHub page"""
    rows = []
    for cells in rows_of(os.path.join(tables, fname)):
        data = plain(cells[0])
        patches = re.sub(r'r=(\d+)', r'<i>r</i> = \1' if fmt != TEXT else r'r = \1', plain(cells[1]))
        rows.append([DS_LONG.get(data, data), patches] + [plain(c, HTML if fmt != TEXT else TEXT) for c in cells[2:]])
    lbfgs = len(rows[0]) == len(GFF_METHODS) + 2    # minibatches: no L-BFGS, which needs exact objective values
    if fmt == TEXT:
        methods = [m for m in GFF_METHODS if lbfgs or m != 'L-BFGS']
        return table(['Data', 'Patches'] + methods, rows, TEXT)
    rest = ['L-BFGS', 'Ohm', 'Ohm-N'] if lbfgs else ['Ohm', 'Ohm-N']
    head = [[('Data', 1, 2, 'left'), ('Patches', 1, 2, 'left'), ('Adam', 3, 1, 'center')]
            + [(m, 1, 2, 'right') for m in rest],
            [(m, 1, 1, 'right') for m in ('nonnegative', 'raw', 'backtrack')]]
    body = [[(r[0], 'left'), (r[1], 'left')] + [(c, 'right') for c in r[2:]] for r in rows]
    return html_table(head, body, len(rows[0]))


def gff_tables(tables, fmt):
    return {'GFF_MAIN': gff_main(tables, fmt),
            'GFF_EXACT': gff_block(tables, 'gff_table_rows.tex', fmt),
            'GFF_MINIBATCH': gff_block(tables, 'mb_block_rows.tex', fmt),
            'INPAINT_EXACT': gff_block(tables, 'gff_inp_rows.tex', fmt),
            'INPAINT_MINIBATCH': gff_block(tables, 'mb_inp_rows.tex', fmt)}


def teacher_table(tables, fmt):
    """tab:teacher-all: as text with the kind of planted model as a column, as HTML with the group rows and the
    grouped header of the paper"""
    rows, body, model = [], [], ''
    for cells in rows_of(os.path.join(tables, 'teacher_table_rows.tex')):
        if len(cells) == 1:                                   # group row
            title = plain(cells[0])
            model = MODEL.get(title, title)
            body.append(title)
            continue
        rows.append([plain(cells[0]), model] + [plain(c) for c in cells[1:]])
        body.append([(plain(cells[0]), 'left')] + [(plain(c, HTML), 'right') for c in cells[1:]])
    if fmt == TEXT:
        return {'TEACHER': table(['Graph', 'Weights'] + TEACHER_METHODS, rows, TEXT)}
    head = [[('Graph', 1, 2, 'left'), ('Adam', 4, 1, 'center')]
            + [(m, 1, 2, 'right') for m in ('L-BFGS', 'Newton', 'Ohm', 'Ohm-N')],
            [(m, 1, 1, 'right') for m in ('raw', 'clamp', 'backtrack', 'log <i>w</i>')]]
    return {'TEACHER': html_table(head, body, 9)}


def ablation_table(tables, fmt):
    rows = []
    for cells in rows_of(os.path.join(tables, 'ablation_rows.tex')):
        if len(cells) == 1:                                   # group row
            rows.append([plain(cells[0], fmt)] + [''] * len(ABLATION_COLS))
        else:
            rows.append([plain(c, fmt) for c in cells])
    return {'ABLATION': table(['Problem'] + ABLATION_COLS, rows, fmt)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--markdown', action='store_true')
    ap.add_argument('--tables', default=None, help='folder with existing *_rows.tex files')
    ap.add_argument('--only', nargs='+', default=['robust', 'gff', 'teacher', 'ablation'])
    a = ap.parse_args()
    fmt = MD if a.markdown else TEXT
    tables = a.tables or generate()
    out = {}
    makers = {'robust': robust_table, 'gff': gff_tables, 'teacher': teacher_table, 'ablation': ablation_table}
    titles = {'ROBUST': 'Planted models: runs of the Adam-type methods at eleven step sizes from 1e-3 to 100; failed: '
                        'left the cone or diverged, accurate: final suboptimality below 1e-6',
              'GFF_MAIN': 'Image patches, 16x16, r = 3: test NLL (nats per pixel) after 2000 iterations with exact '
                          'gradients or 2000 epochs with minibatches of 4000 patches',
              'GFF_EXACT': 'Image patches, exact gradients, 2000 iterations: test NLL (nats per pixel)',
              'GFF_MINIBATCH': 'Image patches, minibatches of 4000 patches, 2000 epochs: test NLL (nats per pixel)',
              'INPAINT_EXACT': 'Image patches, exact gradients: inpainting error (%) on a random half of the pixels',
              'INPAINT_MINIBATCH': 'Image patches, minibatches: inpainting error (%) on a random half of the pixels',
              'TEACHER': 'Planted models: final suboptimality per node, each method at the best of eleven step sizes',
              'ABLATION': 'Ablations of Ohm (final suboptimality / test NLL of every variant at its best step size)'}
    for k in a.only:
        out.update(makers[k](tables, fmt))
    for name, text in out.items():
        if a.markdown:
            print(f'<<<{name}>>>\n{text}\n<<<end>>>')
        else:
            print(titles[name])
            print(text)
            print()
    if not a.markdown:
        print(f'0: zero to machine precision; {DAGGER}: failed at every step size, value before the failure')


if __name__ == '__main__':
    main()
