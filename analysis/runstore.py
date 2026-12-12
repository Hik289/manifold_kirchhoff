"""Run records for the table scripts, read from the compact results/ folder or from raw run files.

Every experiment script writes one JSON record per run, <runs>/<stage>/runs/<name>.json (experiments/run_*.py). The
table scripts read these records through three functions of this module:

    glob(pattern)   paths of the run records that match, e.g. glob(os.path.join(DATA, 'teacher_grid', 'runs', '*.json'))
    load(path)      the record of one run (a dict with the keys of the JSON written by the experiment script)
    exists(path)    whether a run record exists

Two sources are supported.

* Compact results (default): results/<family>/ with family teacher, gff or minibatch.
    runs.csv      one row per run: the configuration and every scalar of the record (final values, status, counts)
    curves.json   the full training curves of the runs that a figure or a table of the paper reads beyond their last
                  point (the runs selected per problem and method, and a few others; see scripts/collect_results.py)
    fields.json   the per-edge arrays of the runs whose arrays a figure or a table of the paper reads (learned weights,
                  inpainting examples; for the teacher family the planted and learned weights of the lr_sweep runs)
  load() rebuilds the record of a run from these files. For a run whose curve is not kept, 'curve' holds its last
  logged point and, on the planted models, before it the first logged point whose objective is within 1e-14 of the
  planted model's (the only points the scripts read from such runs); the record then has curve_complete=False.
  The edge list of an image-patch run with kept weights is rebuilt from the pixel graph (ohm.pixel_graph).
  Failed runs carry the flag left_cone, computed from the run file by results_lib.left_cone when the results were
  collected; failed image-patch runs with inpainting errors at their last evaluation (the record's last_valid, see
  minibatch_lib) keep them in the columns last_inpaint_random and last_inpaint_block, from which load() rebuilds
  last_valid. DATA is the prefix '<results>', so that paths look like '<results>/teacher_grid/runs/<name>.json';
  '<results>/mechanism.json' and '<results>/bench_cost.json' are read from results/ itself.
* Raw run files: with KIRCH_RAW_RUNS=<runs>, DATA is that folder and glob, load and exists are glob.glob, json.load
  and os.path.exists, so that the scripts read the run files of a reproduction directly (scripts/collect_results.py
  turns such a folder into compact results).

KIRCH_RESULTS selects another compact results folder. Generated tables are written to analysis/output/tables (or
KIRCH_TABLES); see table_dir().
"""
import csv
import fnmatch
import glob as _glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get('KIRCH_RESULTS', os.path.join(HERE, '..', 'results')))
RAW = os.environ.get('KIRCH_RAW_RUNS') or None
TABLES = os.environ.get('KIRCH_TABLES', os.path.join(HERE, 'output', 'tables'))
VIRTUAL = '<results>'
DATA = os.path.abspath(RAW) if RAW else VIRTUAL
FAMILIES = ('teacher', 'gff', 'minibatch')
FLOOR = 1e-14              # machine precision of the planted-model objective

# columns of the runs.csv files, and their types (other columns are strings; empty cells are None)
TEACHER_COLS = ['stage', 'name', 'graph', 'teacher', 'task', 'method', 'lr', 'sched', 'epochs', 'signals', 'save_w',
                'n', 'm', 'neg', 'lam_min_rel', 'initial_train', 'fstar_teacher', 'final_epoch', 'final_train',
                'final_test', 'final_werr', 'final_thompson', 'hit', 'hit_train', 'diverged', 'left_cone', 'status',
                'cap_hits', 'backtracks', 'seconds']
GFF_COLS = ['stage', 'name', 'data', 'patch', 'radius', 'batch', 'method', 'lr', 'sched', 'epochs', 'ntrain', 'ntest',
            'n', 'm', 'last_epoch', 'last_train', 'last_test', 'last_neg', 'inpaint_random', 'inpaint_block',
            'last_inpaint_random', 'last_inpaint_block', 'diverged', 'left_cone', 'status', 'seconds']
INT = {'epochs', 'signals', 'n', 'm', 'neg', 'final_epoch', 'last_epoch', 'cap_hits', 'backtracks', 'patch', 'batch',
       'ntrain', 'ntest', 'hit'}
FLOAT = {'lr', 'lam_min_rel', 'initial_train', 'fstar_teacher', 'final_train', 'final_test', 'final_werr',
         'final_thompson', 'hit_train', 'seconds', 'radius', 'last_train', 'last_test', 'last_neg', 'inpaint_random',
         'inpaint_block', 'last_inpaint_random', 'last_inpaint_block'}
BOOL = {'diverged', 'left_cone', 'save_w'}

_cache = {}


def _typed(row):
    out = {}
    for k, v in row.items():
        if v == '':
            out[k] = None
        elif k in INT:
            out[k] = int(v)
        elif k in FLOAT:
            out[k] = float(v)
        elif k in BOOL:
            out[k] = v == 'true'
        else:
            out[k] = v
    return out


def read_rows(family, root=None):
    """Rows of <results>/<family>/runs.csv as dicts with typed values (None for empty cells), in file order."""
    path = os.path.join(root or RESULTS, family, 'runs.csv')
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return [_typed(r) for r in csv.DictReader(f)]


def read_json(family, name, root=None):
    path = os.path.join(root or RESULTS, family, name)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _index():
    """(stage, name) -> (family, row) over the three families, and the runs in file order."""
    if 'index' not in _cache:
        index, order = {}, []
        for fam in FAMILIES:
            for row in read_rows(fam):
                key = (row['stage'], row['name'])
                index[key] = (fam, row)
                order.append(key)
        _cache['index'], _cache['order'] = index, order
    return _cache['index'], _cache['order']


def _family_json(fam, name):
    key = (fam, name)
    if key not in _cache:
        _cache[key] = read_json(fam, name)
    return _cache[key]


def _split(path):
    """(stage, file name) of a virtual run path, or (None, file name) for a file at the top of results/."""
    rel = path[len(VIRTUAL):].strip('/').split('/')
    if len(rel) == 1:
        return None, rel[0]
    return rel[0], rel[-1]


def _vpath(stage, name):
    return '/'.join([VIRTUAL, stage, 'runs', name + '.json'])


def as_points(c):
    """A curve stored by columns ({'epoch': [...], 'train': [...], ...}) as the list of logged points."""
    if not c:
        return []
    keys = list(c)
    return [{k: v for k, v in zip(keys, vals) if v is not None} for vals in zip(*(c[k] for k in keys))]


def _pixel_edges(patch, radius):
    """Edge list [[i, j], ...] of the pixel graph of experiments/run_gmrf.py (cached)."""
    key = ('edges', patch, radius)
    if key not in _cache:
        try:
            from ohm import pixel_graph
        except ImportError:
            sys.path.insert(0, os.path.join(HERE, '..', 'src'))
            from ohm import pixel_graph
        _, src, dst = pixel_graph(patch, radius)
        _cache[key] = [[int(i), int(j)] for i, j in zip(src, dst)]
    return _cache[key]


def record(fam, row):
    """The record of one run as the experiment script wrote it, rebuilt from its row and its kept curve and arrays."""
    run = row['stage'] + '/' + row['name']
    if fam == 'teacher':
        cfg = {k: row[k] for k in ('graph', 'task', 'teacher', 'method', 'lr', 'epochs', 'signals', 'sched')}
        if row['save_w'] is not None:
            cfg['save_w'] = row['save_w']
        last = {k: row['final_' + k] for k in ('epoch', 'train', 'test', 'werr', 'thompson')}
        rec = dict(config=cfg, n=row['n'], m=row['m'], teacher_info=dict(neg=row['neg'], lam_min_rel=row['lam_min_rel']),
                   initial_train=row['initial_train'], cap_hits=row['cap_hits'], backtracks=row['backtracks'])
        if row['fstar_teacher'] is not None:
            rec['fstar_teacher'] = row['fstar_teacher']
    else:
        cfg = {k: row[k] for k in ('data', 'patch', 'radius', 'ntrain', 'ntest', 'method', 'lr', 'epochs', 'sched')}
        if row['batch']:
            cfg['batch'] = row['batch']
        last = {k: row['last_' + k] for k in ('epoch', 'train', 'test', 'neg')}
        rec = dict(config=cfg, n=row['n'], m=row['m'], patch=row['patch'])
        for k in ('inpaint_random', 'inpaint_block'):
            if row[k] is not None:
                rec[k] = row[k]
        lv = {k: row.get('last_' + k) for k in ('inpaint_random', 'inpaint_block')}
        if any(v is not None for v in lv.values()):     # a failed run: the values at its last evaluation
            rec['last_valid'] = dict(epoch=row['last_epoch'], **lv)
    has_last = last['epoch'] is not None
    last = {k: v for k, v in last.items() if v is not None}
    curve = _family_json(fam, 'curves.json').get(run)
    if curve is not None:
        rec['curve'], rec['curve_complete'] = as_points(curve), True
    else:
        pts = []
        if fam == 'teacher' and row['hit'] is not None and row['hit'] != last.get('epoch'):
            pts.append(dict(epoch=row['hit'], train=row['hit_train']))
        if has_last:
            pts.append(last)
        rec['curve'], rec['curve_complete'] = pts, False
    if fam == 'teacher':
        rec['final'] = dict(last) if has_last else {}
    else:
        rec['final'] = dict(last) if has_last else None
    rec.update(status=row['status'] or '', diverged=bool(row['diverged']), done=True, seconds=row['seconds'])
    if row['left_cone'] is not None:
        rec['left_cone'] = row['left_cone']
    fields = _family_json(fam, 'fields.json').get(run)
    if fields:
        if fam == 'teacher':
            prob = fields.get('problem')
            if prob is not None:
                rec.update(_family_json(fam, 'fields.json')['problems'][prob])
            rec.update({k: v for k, v in fields.items() if k != 'problem'})
        else:
            rec.update(fields)
            if 'w_final' in fields:
                rec['edges'] = _pixel_edges(row['patch'], row['radius'])
    rec['run'] = run
    return rec


def glob(pattern):
    """Paths of the run records matching pattern (a path under DATA with shell wildcards in its last component), in
    the order in which the run files were read when the results were collected."""
    if RAW:
        return _glob.glob(pattern)
    stage, pat = _split(pattern)
    index, order = _index()
    return [_vpath(st, name) for st, name in order
            if fnmatch.fnmatchcase(st, stage) and fnmatch.fnmatchcase(name + '.json', pat)]


def exists(path):
    if RAW:
        return os.path.exists(path)
    stage, name = _split(path)
    if stage is None:
        return os.path.exists(os.path.join(RESULTS, name))
    return (stage, name[:-5]) in _index()[0]


def load(path):
    """The record of the run at path, or the JSON file '<results>/<file>.json' (mechanism.json, bench_cost.json)."""
    if RAW:
        with open(path) as f:
            return json.load(f)
    stage, name = _split(path)
    if stage is None:
        with open(os.path.join(RESULTS, name)) as f:
            return json.load(f)
    key = (stage, name[:-5])
    index = _index()[0]
    if key not in index:
        raise FileNotFoundError(f'{path}: no such run in {RESULTS}')
    return record(*index[key])


def relname(path):
    """'<stage>/runs/<name>.json' (or '<stage>/<name>.json') of a run path, for messages."""
    parts = os.path.normpath(path).replace(os.sep, '/').split('/')
    return '/'.join(parts[-3:] if len(parts) >= 3 and parts[-2] == 'runs' else parts[-2:])


def table_dir():
    """The folder of the generated tables (created if needed)."""
    os.makedirs(TABLES, exist_ok=True)
    return TABLES


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
