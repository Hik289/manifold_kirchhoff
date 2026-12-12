"""Appendix tables from the run files: trust-region controls, teachers near the stability boundary, and the numerical
checks of the theory. Writes analysis/output/tables/control_rows.tex, margin_rows.tex and checks_rows.tex."""
import os, json, glob, math, statistics, collections
from results_lib import DATA, load_teacher
import runstore as RS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SD = RS.table_dir()
GN = {'ieee57': 'IEEE 57', 'ieee118': 'IEEE 118', 'ieee300': 'IEEE 300', 'lesmis': r"Les Mis\'erables", 'karate': 'Karate',
      'grid20': 'Grid', 'knn10': '10-NN', 'complete30': '$K_{30}$', 'barbell15': 'Barbell'}
TN = {'real': 'real', 'pos4': 'positive', 'sgm4': 'signed', 'sgn4': 'signed, 60\\%'}


def sci(v):
    if v is None or not math.isfinite(v):
        return r'\failval{failed}'
    if v < 1e-14:
        return r'$<\!10^{-14}$'
    e = int(math.floor(math.log10(v))); mant = v / 10 ** e
    if mant >= 9.95:
        mant, e = 1.0, e + 1
    return f'${mant:.1f}\\!\\cdot\\!10^{{{e}}}$'


def best_runs(folder, pattern):
    out = collections.defaultdict(lambda: float('inf'))
    for f in RS.glob(os.path.join(DATA, folder, 'runs', pattern)):
        d = RS.load(f); c = d['config']
        fin = d.get('final') or {}; tr = fin.get('train'); fs = d.get('fstar_teacher')
        ok = (not d.get('diverged')) and tr is not None and math.isfinite(tr)
        v = max(tr - fs, 1e-16) if ok else float('inf')
        key = (c['graph'], c['teacher'], c['method'])
        out[key] = min(out[key], v)
    return out


def bold_row(vals):
    fin = [v for v in vals if math.isfinite(v)]
    b = min(fin) if fin else float('nan')
    return [(r'\best{' + sci(v) + '}') if (math.isfinite(v) and (v <= max(b, 1e-14) * 1.0001 or v < 1e-14)) else sci(v) for v in vals]


def main():
    order = [(g, t) for g in ['ieee57', 'ieee118', 'ieee300', 'lesmis', 'karate', 'grid20', 'knn10', 'complete30', 'barbell15']
             for t in ['real', 'pos4', 'sgm4']]
    # ---- controls: the Kirchhoff trust region given to the baselines
    T = load_teacher(); C = best_runs('control', '*_kl_*.json')
    rows = []
    for g, t in order:
        row = T.get((g, t, 'kl'))
        if not row:
            continue
        vals = [row['adam_bt']['obj'], C[(g, t, 'adam_bt_tr')], row['logadam']['obj'], C[(g, t, 'logadam_tr')], row['kadam_d']['obj']]
        rows.append(f'{GN[g]} & {TN[t]} & ' + ' & '.join(bold_row(vals)) + r' \\')
    open(os.path.join(SD, 'control_rows.tex'), 'w').write('\n'.join(rows) + '\n')
    # ---- teachers near the stability boundary (negative edges at 60% of their limit)
    M = best_runs('margin', '*.json'); rows = []
    for g in ['lesmis', 'karate', 'ieee300']:
        vals = [M[(g, 'sgn4', m)] for m in ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d', 'ours_ng3']]
        rows.append(f'{GN[g]} & ' + ' & '.join(bold_row(vals)) + r' \\')
    open(os.path.join(SD, 'margin_rows.tex'), 'w').write('\n'.join(rows) + '\n')
    # ---- numerical checks of the theory
    mech = RS.load(os.path.join(DATA, 'mechanism.json'))
    sp = mech['spectral']
    lo_tr = min(v[0] for k, v in sp.items() if k.startswith('kadam_d')); hi_tr = max(v[1] for k, v in sp.items() if k.startswith('kadam_d'))
    lo_no = min(v[0] for k, v in sp.items() if k.startswith('kadam_rho1e9')); hi_no = max(v[1] for k, v in sp.items() if k.startswith('kadam_rho1e9'))
    sc = []
    for f in RS.glob(os.path.join(DATA, 'scoring', 'runs', '*_kl_ours_ng3n.json')):
        d = RS.load(f); c = d['curve']; fs = d['fstar_teacher']; n = d['n']
        hit = next((q['epoch'] for q in c if q['train'] - fs < 1e-14), None)
        df0 = (d['initial_train'] - fs) * n
        sc.append((d['cap_hits'], 6 * df0 / (1 / 3) ** 2, hit))
    bb = mech['barbell']; ks = sorted(int(k) for k in bb)
    slope = lambda c: math.log(bb[str(ks[-1])][c]['iterations'] / bb[str(ks[0])][c]['iterations']) / math.log(ks[-1] / ks[0])
    rg = mech['range']; rs = sorted(int(r) for r in rg)
    eps = 0.05
    raw_ok = all(rg[str(r)]['raw'] >= ((1 - eps) * r - 1) / (2 * eps) for r in rs)
    frm_ok = all(rg[str(r)]['frame'] <= math.ceil((1 + 2 * eps) * math.log(r) / eps) for r in rs)
    caps = collections.defaultdict(list)
    for f in RS.glob(os.path.join(DATA, 'capstats', 'runs', '*.json')):
        d = RS.load(f)
        if d.get('cap_hits') is not None and not d['diverged']:
            caps[d['config']['lr']].append(d['cap_hits'] / 2000)
    med = lambda lr: statistics.median(caps[lr])
    rows = [
        r'\Cref{thm:main-step} & eigenvalues of $\Lap(w_t)^+\Lap(w_{t+1})$ in $[1-\rho,1+\rho]=[0.5,1.5]$ & '
        f'$[{lo_tr:.2f},{hi_tr:.2f}]$; without the trust region $[{lo_no / 10 ** math.floor(math.log10(lo_no)):.0f}\\cdot10^{{{math.floor(math.log10(lo_no))}}},{hi_no:.0f}]$' + r' \\',
        r'\Cref{prop:main-scoring} & at most $6\Delta f/\rho^2$ shortened steps, then $\lambda_{k+1}\le(\lambda_k/(1-\lambda_k))^2$ & '
        f'{min(s[0] for s in sc)} to {max(s[0] for s in sc)} shortened steps against bounds of {min(s[1] for s in sc):.0f} to ${max(s[1] for s in sc) / 1e5:.1f}\\cdot10^5$; '
        f'gap $<10^{{-14}}$ at most {max(s[2] - s[0] for s in sc)} steps later' + r' \\',
        r'\Cref{prop:main-barbell} & iterations $\propto\kappa$: slopes $2$, $1$, $0$ in $k$ & '
        f'measured slopes ${slope("log"):.2f}$, ${slope("frame"):.2f}$, ${slope("kirchhoff"):.2f}$ for $k=4,\\dots,32$' + r' \\',
        r'\Cref{thm:main-range} & raw $\ge((1-\varepsilon)r_w-1)/(2\varepsilon)$, frame $\le\lceil(1+2\varepsilon)\log(r_w)/\varepsilon\rceil$ & '
        + (f'both bounds hold for $r_w=10,\\dots,10^6$: raw {rg[str(rs[0])]["raw"]} to ${rg[str(rs[-1])]["raw"] / 10 ** math.floor(math.log10(rg[str(rs[-1])]["raw"])):.1f}\\cdot10^{{{math.floor(math.log10(rg[str(rs[-1])]["raw"]))}}}$ steps, frame {rg[str(rs[0])]["frame"]} to {rg[str(rs[-1])]["frame"]}' if raw_ok and frm_ok else 'a bound is violated') + r' \\',
        r'Trust region & fraction of shortened steps of \our{} & '
        f'median {100 * med(0.1):.1f}\\% at $\\eta=0.1$, {100 * med(1.0):.0f}\\% at $\\eta=1$, {100 * med(10.0):.0f}\\% at $\\eta=10$' + r' \\',
    ]
    open(os.path.join(SD, 'checks_rows.tex'), 'w').write('\n'.join(rows) + '\n')
    # the minibatch wave is tabulated by make_minibatch_tex.py

if __name__ == '__main__':
    main()
