"""Loader for the minibatch (stochastic-gradient) Gaussian-free-field wave: the runs of final_minibatch (results/minibatch, read through runstore.py).
Each run: one method, one step size, 2000 epochs of minibatches of 4000 training patches (5 steps per epoch),
cosine schedule. The step size of every method is selected by the final training NLL on the full training set; when
every step size of a method failed, by the training NLL at the last evaluation before the failure.
A failed run reports the values of its last evaluation (curve[-1]); its inpainting errors there are the record's
last_valid (written by experiments/run_gmrf.py; in the compact results, rebuilt by runstore.load) or, with raw run
files, come from a re-run of the same configuration that keeps the last iterate in the cone (folder last_valid/, same
file name; the re-run must reproduce the stored curve)."""
import json, os, glob, math, collections
import runstore as RS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = RS.DATA                      # results/ (see runstore.py)
METHODS = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d', 'ours_ng']
BASE = ['adam', 'adam_clamp', 'adam_bt', 'logadam']
ABL = ['kadam_d', 'ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9']


def _fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _last_valid(d, folder, f, curve):
    """inpainting errors at the last evaluation of a failed run (None if absent): the record's last_valid, else, with
    raw run files, those of its re-run in last_valid/ (scripts/collect_results.py reads them through this function)"""
    lv = d.get('last_valid')
    g = os.path.join(DATA, folder, 'last_valid', os.path.basename(f))
    if lv is None and RS.RAW and os.path.exists(g):
        r = json.load(open(g))
        c = r.get('curve') or []
        assert [q['epoch'] for q in c] == [q['epoch'] for q in curve], g
        assert all(abs(q['train'] - p['train']) <= 1e-8 * max(1.0, abs(p['train'])) and
                   abs(q['test'] - p['test']) <= 1e-8 * max(1.0, abs(p['test'])) for q, p in zip(c, curve)), g
        lv = r['last_valid']
    assert lv is None or lv['epoch'] == curve[-1]['epoch'], f
    return lv


def load(folder='final_minibatch'):
    """runs[(ds, radius)][method][lr] = record; best[(ds, radius)][method] = record with the lowest final train NLL
    (a failed grid: the lowest train NLL at the last evaluation, last_train)."""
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
        if failed:      # the values at the last evaluation before the failure
            lv = _last_valid(d, folder, f, c) if c else None
            rec.update(last_train=fin['train'] if _fin(fin.get('train')) else float('inf'),
                       last_test=fin.get('test'), last_epoch=fin.get('epoch'),
                       last_inpaint_random=lv['inpaint_random'] if lv else None,
                       last_inpaint_block=lv['inpaint_block'] if lv else None)
        runs[(cfg['data'], float(cfg['radius']))][meth][rec['lr']] = rec
    best = collections.defaultdict(dict)
    for key, bym in runs.items():
        for meth, bylr in bym.items():
            ok = [r for r in bylr.values() if not r['failed']]
            if ok:
                best[key][meth] = min(ok, key=lambda r: r['train'])
            else:
                best[key][meth] = min(bylr.values(), key=lambda r: (r['last_train'], r['lr']))
    return runs, best
