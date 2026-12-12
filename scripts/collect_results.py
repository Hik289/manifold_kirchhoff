"""Collect the run files of the experiments (one JSON per run, written by experiments/run_*.py into
<runs>/<stage>/runs/) into the compact results/ folder that the table scripts read (analysis/runstore.py).

  results/<family>/runs.csv     every run of the job lists: configuration, final values, status, counters
  results/<family>/curves.json  full training curves of the runs that the scripts read beyond their last point: the
                                run selected per problem and method by the loaders of the paper (results_lib.load_teacher,
                                results_lib.load_gff, minibatch_lib.load), the Fisher-scoring check (stage scoring) and
                                the runs that failed within their first 400 iterations
  results/<family>/fields.json  per-edge arrays: learned weights and inpainting examples of the selected 16 x 16
                                image-patch runs, and the planted and learned weights of the lr_sweep runs
  results/<family>/selected.csv the run selected per problem and method (lowest final training objective over the
                                step sizes, as in the paper's tables): step size and final values, one row each
  results/mechanism.json, results/bench_cost.json  copied from <runs> (analysis/mechanism.py, experiments/bench_cost.py)

family: teacher (planted models), gff (image patches, exact gradients) or minibatch (image patches, minibatches).
Only the runs of the job lists of experiments/make_jobs.py are collected; other files in <runs> are counted and
skipped. Rows are written in the order in which the loaders of the paper read the run files (glob order for the
planted models, sorted names for the image patches), so that ties in the step-size selection resolve as they do on
the run files. Failed runs get the flag left_cone of results_lib.left_cone, computed from the run file, and failed
image-patch runs the inpainting errors at their last evaluation (last_inpaint_random, last_inpaint_block): the
record's last_valid (experiments/run_gmrf.py), else that of a re-run of the same configuration in
<runs>/<stage>/last_valid/<name>.json, which must reproduce the stored curve (minibatch_lib._last_valid).

usage: python scripts/collect_results.py [--runs runs] [--out results] [--family teacher gff minibatch]
       (runs: $KIRCH_RUNS, else runs/ at the repository root)
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))

STAGES = {
    'teacher': ['teacher_grid', 'final_teacher', 'second', 'scoring', 'control', 'capstats', 'margin',
                'ablation_grid', 'lr_sweep'],
    'gff': ['gff_grid', 'second', 'final_gff_grid', 'final_gff', 'lbfgs32', 'ablation_grid'],
    'minibatch': ['final_minibatch', 'final_minibatch_eps'],
}
EARLY = 400            # failed runs that stopped within this many iterations keep their full curve


def cell(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, float):
        return repr(v)
    return str(v)


def family_of(cfg):
    if 'graph' in cfg:
        return 'teacher'
    return 'minibatch' if cfg.get('batch') else 'gff'


def stage_files(runs, stage, family):
    """Run files of one stage in the order in which the loaders read them."""
    files = glob.glob(os.path.join(runs, stage, 'runs', '*.json')) + glob.glob(os.path.join(runs, stage, '*.json'))
    return files if family == 'teacher' else sorted(files)


def hit_point(curve, fs):
    """first logged point whose objective is within 1e-14 of the planted model's (the tie-break of load_teacher)"""
    return next((q for q in curve if fs is not None and q['train'] - fs < 1e-14), None)


def teacher_row(stage, name, d, left):
    c, fin, info = d['config'], d.get('final') or {}, d.get('teacher_info') or {}
    curve = d.get('curve') or []
    assert fin == (curve[-1] if curve else {}), name
    fs = d.get('fstar_teacher')
    hp = hit_point(curve, fs)
    return dict(stage=stage, name=name, graph=c['graph'], teacher=c['teacher'], task=c['task'], method=c['method'],
                lr=float(c['lr']), sched=c.get('sched'), epochs=c.get('epochs'), signals=c.get('signals'),
                save_w=c.get('save_w'), n=d.get('n'), m=d.get('m'), neg=info.get('neg'),
                lam_min_rel=info.get('lam_min_rel'), initial_train=d.get('initial_train'), fstar_teacher=fs,
                final_epoch=fin.get('epoch'), final_train=fin.get('train'), final_test=fin.get('test'),
                final_werr=fin.get('werr'), final_thompson=fin.get('thompson'),
                hit=hp['epoch'] if hp else None, hit_train=hp['train'] if hp else None,
                diverged=bool(d.get('diverged')), left_cone=left, status=d.get('status', ''),
                cap_hits=d.get('cap_hits'), backtracks=d.get('backtracks'), seconds=d.get('seconds'))


def gff_row(stage, name, d, left, lv=None):
    """lv: inpainting errors at the last evaluation of a failed run (minibatch_lib._last_valid), or None"""
    c = d['config']
    curve = d.get('curve') or []
    last = curve[-1] if curve else {}
    assert d.get('final') == (curve[-1] if curve else None), name
    return dict(stage=stage, name=name, data=c['data'], patch=c['patch'], radius=float(c['radius']),
                batch=c.get('batch') or 0, method=c['method'], lr=float(c['lr']), sched=c.get('sched'),
                epochs=c.get('epochs'), ntrain=c.get('ntrain'), ntest=c.get('ntest'), n=d.get('n'), m=d.get('m'),
                last_epoch=last.get('epoch'), last_train=last.get('train'), last_test=last.get('test'),
                last_neg=last.get('neg'), inpaint_random=d.get('inpaint_random'),
                inpaint_block=d.get('inpaint_block'), last_inpaint_random=lv['inpaint_random'] if lv else None,
                last_inpaint_block=lv['inpaint_block'] if lv else None, diverged=bool(d.get('diverged')),
                left_cone=left, status=d.get('status', ''), seconds=d.get('seconds'))


def columns(curve):
    """A curve (list of logged points) stored by columns."""
    keys = []
    for q in curve:
        keys += [k for k in q if k not in keys]
    return {k: [q.get(k) for q in curve] for k in keys}


def write_csv(path, cols, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(cols)
        for r in rows:
            w.writerow([cell(r.get(k)) for k in cols])


def dump(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))


def selected_files(family):
    """run files selected per problem and method by the loaders of the paper (read from the raw run files)"""
    import results_lib as RL
    import minibatch_lib as MB
    if family == 'teacher':
        sel = RL.load_teacher()
        return {rec['file'] for row in sel.values() for rec in row.values()}, sel
    if family == 'gff':
        sel = RL.load_gff()
        return {rec['file'] for row in sel.values() for rec in row.values()}, sel
    _, best = MB.load()
    return {rec['file'] for row in best.values() for rec in row.values()}, best


SELECTED_COLS = {
    'teacher': ['graph', 'teacher', 'task', 'method', 'lr', 'gap', 'final_train', 'final_test', 'final_werr',
                'hit_epoch', 'diverged', 'status', 'run'],
    'gff': ['data', 'patch', 'radius', 'method', 'lr', 'train_nll', 'test_nll', 'inpaint_random', 'inpaint_block',
            'diverged', 'status', 'run'],
    'minibatch': ['data', 'patch', 'radius', 'method', 'lr', 'train_nll', 'test_nll', 'inpaint_random',
                  'inpaint_block', 'failed', 'status', 'run'],
}


def run_name(path):
    """'<stage>/<name>' of a run file path <runs>/<stage>/runs/<name>.json or <runs>/<stage>/<name>.json"""
    parts = os.path.normpath(path).split(os.sep)
    stage = parts[-3] if parts[-2] == 'runs' else parts[-2]
    return f'{stage}/{parts[-1][:-5]}'


def selected_rows(family, sel):
    """one row per problem and method: the run that the paper's loaders select (method names as in the tables:
    ours_ng is Ohm-N, the baselines' _e16 variants are merged into the baseline)"""
    rows = []
    for key in sorted(sel, key=str):
        for meth in sorted(sel[key]):
            r = sel[key][meth]
            if family == 'teacher':
                g, t, task = key
                fin = lambda x: x if (x is not None and math.isfinite(x)) else None
                rows.append(dict(graph=g, teacher=t, task=task, method=meth, lr=r['lr'],
                                 gap=fin(r['obj']) if r.get('fstar') is not None else None,
                                 final_train=None if r['obj'] == float('inf') else
                                 (r['obj'] + r['fstar'] if r.get('fstar') is not None else r['obj']),
                                 final_test=r.get('test'), final_werr=r.get('werr'),
                                 hit_epoch=r['hit'] if math.isfinite(r['hit']) else None,
                                 diverged=bool(r.get('diverged')), status=r.get('status', ''), run=run_name(r['file'])))
            else:
                ds, *rest = key
                patch, radius = (rest if family == 'gff' else (16, rest[0]))
                failed = bool(r.get('failed', r.get('diverged')))
                row = dict(data=ds, patch=patch, radius=radius, method=meth, lr=r['lr'],
                           train_nll=None if failed or not math.isfinite(r['train']) else r['train'],
                           test_nll=None if failed else r.get('test'), inpaint_random=r.get('inpaint_random'),
                           inpaint_block=r.get('inpaint_block'), status=r.get('status', ''), run=run_name(r['file']))
                row['diverged' if family == 'gff' else 'failed'] = failed
                rows.append(row)
    return rows


def collect(family, runs, out, wanted):
    import results_lib as RL
    import minibatch_lib as MB
    import runstore as RS
    from ohm import pixel_graph
    sel_files, sel = selected_files(family)
    rows, curves, fields, skipped, seen, kept = [], {}, {}, 0, set(), set()
    problems = {}
    for stage in STAGES[family]:
        for f in stage_files(runs, stage, family):
            name = os.path.basename(f)[:-5]
            d = json.load(open(f))
            if family_of(d['config']) != family:
                continue
            if (stage, name) not in wanted:
                skipped += 1
                continue
            seen.add((stage, name))
            run = f'{stage}/{name}'
            kept.add(f)
            left = RL.left_cone(d)
            curve = d.get('curve') or []
            failed = bool(d.get('diverged')) or not curve or not math.isfinite(curve[-1]['train'])
            if family == 'teacher':
                rows.append(teacher_row(stage, name, d, left))
            else:
                rows.append(gff_row(stage, name, d, left, MB._last_valid(d, stage, f, curve) if failed and curve
                                    else None))
            if f in sel_files or stage == 'scoring' or (failed and curve and curve[-1]['epoch'] <= EARLY):
                curves[run] = columns(curve)
            if family == 'teacher' and 'w_final' in d:
                prob = f"{d['config']['graph']}_{d['config']['teacher']}"
                p = problems.setdefault(prob, dict(edges=d['edges'], w_teacher=d['w_teacher']))
                assert p['edges'] == d['edges'] and p['w_teacher'] == d['w_teacher'], run
                fields[run] = dict(problem=prob, w_final=d['w_final'])
            if family != 'teacher' and f in sel_files and d['config']['patch'] == 16:
                keep = {k: d[k] for k in ('w_final', 'inpaint_examples') if k in d}
                if 'w_final' in keep:
                    _, src, dst = pixel_graph(d['config']['patch'], d['config']['radius'])
                    assert d['edges'] == [[int(i), int(j)] for i, j in zip(src, dst)], run
                if keep:
                    fields[run] = keep
    missing = sorted(f'{s}/{n}' for s, n in wanted if (s, n) not in seen and wanted[(s, n)] == family)
    print(f'{family}: {len(rows)} runs collected, {len(curves)} curves and {len(fields)} sets of per-edge arrays kept, '
          f'{skipped} files not in the job lists skipped, {len(missing)} runs of the job lists missing')
    unsel = sorted(sel_files - kept)
    assert not unsel, f'selected runs outside the job lists: {unsel[:3]}'
    dst = os.path.join(out, family)
    os.makedirs(dst, exist_ok=True)
    write_csv(os.path.join(dst, 'runs.csv'), RS.TEACHER_COLS if family == 'teacher' else RS.GFF_COLS, rows)
    write_csv(os.path.join(dst, 'selected.csv'), SELECTED_COLS[family], selected_rows(family, sel))
    dump(os.path.join(dst, 'curves.json'), curves)
    if family == 'teacher':
        dump(os.path.join(dst, 'fields.json'), dict(problems=problems, **fields))
    else:
        dump(os.path.join(dst, 'fields.json'), fields)
    path = os.path.join(dst, 'missing_runs.txt')
    if missing:
        with open(path, 'w') as f:
            f.write('\n'.join(missing) + '\n')
    elif os.path.exists(path):
        os.remove(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=os.environ.get('KIRCH_RUNS', os.path.join(REPO, 'runs')),
                    help='folder of the stage folders (default: $KIRCH_RUNS, else runs/)')
    ap.add_argument('--out', default=os.path.join(REPO, 'results'))
    ap.add_argument('--family', nargs='+', default=['teacher', 'gff', 'minibatch'], choices=list(STAGES))
    a = ap.parse_args()
    runs = os.path.abspath(a.runs)
    os.environ['KIRCH_RAW_RUNS'] = runs          # the loaders read the run files themselves
    sys.path.insert(0, os.path.join(REPO, 'analysis'))
    sys.path.insert(0, os.path.join(REPO, 'experiments'))
    import common  # noqa: F401  (makes the package importable from the source tree)
    import make_jobs
    wanted = make_jobs.wanted_runs()
    os.makedirs(a.out, exist_ok=True)
    for fam in a.family:
        collect(fam, runs, a.out, wanted)
    for extra in ('mechanism.json', 'bench_cost.json'):
        src = os.path.join(runs, extra)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(a.out, extra))
            print('copied', extra)


if __name__ == '__main__':
    main()
