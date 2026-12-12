"""Loader for the minibatch (stochastic-gradient) Gaussian-free-field wave: the runs of final_minibatch (results/minibatch, read through runstore.py).
Each run: one method, one step size, 2000 epochs of minibatches of 4000 training patches (5 steps per epoch),
cosine schedule. The step size of every method is selected by the final training NLL on the full training set."""
import json, os, glob, math, collections
import runstore as RS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = RS.DATA                      # results/ (see runstore.py)
METHODS = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d', 'ours_ng']
BASE = ['adam', 'adam_clamp', 'adam_bt', 'logadam']
ABL = ['kadam_d', 'ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9']


def _fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def load(folder='final_minibatch'):
    """runs[(ds, radius)][method][lr] = record; best[(ds, radius)][method] = record with the lowest final train NLL."""
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in sorted(RS.glob(os.path.join(DATA, folder, 'runs', 'gmrf_*_b4000_*.json'))):
        d = RS.load(f)
        cfg = d['config']; meth = cfg['method']
        if meth == 'ours_ng3':
            meth = 'ours_ng'
        c = d.get('curve') or []
        fin = c[-1] if c else {}
        failed = bool(d.get('diverged')) or not _fin(fin.get('train'))
        why = ''
        if failed:
            st = d.get('status', '')
            why = 'left' if 'OutsideCone' in st else 'diverged'
        rec = dict(method=meth, lr=float(cfg['lr']), train=fin.get('train') if not failed else float('inf'),
                   test=fin.get('test') if not failed else float('inf'), neg=fin.get('neg'),
                   inpaint_random=d.get('inpaint_random'), inpaint_block=d.get('inpaint_block'), curve=c,
                   failed=failed, why=why, status=d.get('status', ''), seconds=d.get('seconds'),
                   n=d.get('n'), m=d.get('m'), file=f, epochs_done=fin.get('epoch'))
        runs[(cfg['data'], float(cfg['radius']))][meth][rec['lr']] = rec
    best = collections.defaultdict(dict)
    for key, bym in runs.items():
        for meth, bylr in bym.items():
            ok = [r for r in bylr.values() if not r['failed']]
            if ok:
                best[key][meth] = min(ok, key=lambda r: r['train'])
            else:
                best[key][meth] = min(bylr.values(), key=lambda r: r['lr'])
    return runs, best
