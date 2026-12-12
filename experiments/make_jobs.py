"""Write the job lists of the paper's three waves of runs, one line per run: <out.json> <lane> <command>.

  teacher    the sixteen teacher problems (CPU, 4091 runs): the step-size grids of the first-order methods on the
             Gaussian-free-field (kl) and voltage (volt) objectives, Ohm-N, L-BFGS and damped Newton, the
             Fisher-scoring check, the trust-region controls, the reruns that count the shortened steps, the teachers
             near the stability limit, the teacher ablations, and the runs that store the learned conductances
  gff        Gaussian free fields of image patches with exact gradients (510 runs): 16 x 16 step-size grids, L-BFGS on
             16 x 16 and 32 x 32 patches and the image ablations (CPU); the 32 x 32 step-size grids and Ohm-N (GPU)
  minibatch  the same 16 x 16 fields with minibatches of 4000 patches, the ablations on SVHN, and Adam + backtracking
             with Adam's epsilon 1e-16 on SVHN (GPU, 213 runs)

Every run writes <root>/<stage>/runs/<name>.json (lr_sweep: <root>/lr_sweep/<name>.json); the stages are the
folders that scripts/collect_results.py reads: teacher_grid, final_teacher, second, scoring, control, capstats,
margin, ablation_grid, lr_sweep, gff_grid, final_gff, final_gff_grid, lbfgs32, final_minibatch and
final_minibatch_eps. The lane tells jobqueue.py where to run a job; it appends --device cpu or --device cuda to the
command. All runs last 2000 epochs and use the cosine schedule, except L-BFGS, damped Newton and the Fisher-scoring
check, whose step lengths are set by a line search or by the analysis (constant schedule).

usage: python experiments/make_jobs.py teacher|gff|minibatch|all [--root runs] [--cpu_only]
       python experiments/jobqueue.py runs/jobs_teacher.txt K C [GPU list]
"""
import argparse
import os
import shlex
import sys

from common import runs_root

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

LRS11 = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]   # common grid of the first-order methods
LRS8 = LRS11[:8]
LRS6 = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]                                      # minibatch grid
PROBLEMS = [('ieee57', 'real'), ('ieee118', 'real'), ('ieee300', 'pos4'), ('ieee300', 'sgm4'),
            ('lesmis', 'pos4'), ('lesmis', 'sgm4'), ('karate', 'pos4'), ('karate', 'sgm4'),
            ('grid20', 'pos4'), ('grid20', 'sgm4'), ('knn10', 'pos4'), ('knn10', 'sgm4'),
            ('complete30', 'pos4'), ('complete30', 'sgm4'), ('barbell15', 'pos4'), ('barbell15', 'sgm4')]
FIRST = ['adam', 'adam_clamp', 'adam_bt', 'logadam', 'kadam_d']
EPS16 = ['adam_e16', 'adam_clamp_e16', 'adam_bt_e16', 'logadam_e16']        # baselines with Adam's epsilon 1e-16
ABL = ['ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9']           # ablations of Ohm
ABL_TEACH = [('lesmis', 'sgm4'), ('karate', 'sgm4'), ('grid20', 'sgm4'), ('ieee300', 'sgm4'), ('knn10', 'pos4'),
             ('lesmis', 'pos4')]
MARGIN = [('lesmis', 'sgn4'), ('karate', 'sgn4'), ('ieee300', 'sgn4')]       # negative edges at 60% of their limit
SWEEP = [('lesmis', 'sgm4'), ('ieee300', 'sgm4'), ('ieee118', 'real')]       # problems of the step-size sweeps
GFF16 = [(d, r) for d in ('cifar10', 'svhn', 'fmnist') for r in (2.0, 3.0)]
GFF32 = [('cifar10', 2.0), ('svhn', 2.0)]
# the 32 x 32 grid {0.01, ..., 3}, run in two parts (first final_gff, then final_gff_grid)
GRID32 = {'final_gff': {'adam': [0.01, 0.03, 0.1], 'adam_bt': [0.01, 0.03, 0.1], 'adam_clamp': [0.01, 0.03, 0.1],
                        'kadam_d': [0.03, 0.1, 0.3], 'logadam': [0.03, 0.1, 0.3]},
          'final_gff_grid': {'adam': [0.3, 1.0, 3.0], 'adam_bt': [0.3, 1.0, 3.0], 'adam_clamp': [0.3, 1.0, 3.0],
                             'kadam_d': [0.01, 1.0, 3.0], 'logadam': [0.01, 1.0, 3.0]}}


def script(name):
    """the command that runs the experiment script `name` with this Python interpreter (shell-quoted)"""
    return f'{shlex.quote(PY)} {shlex.quote(os.path.join(HERE, name))}'


FLAT = {'lr_sweep'}          # stages whose run files sit directly in <root>/<stage>/ (as in the paper's run folder)


class Jobs:
    """Job lines of one wave; runs holds (stage, name) of every line."""

    def __init__(self, root, cpu_only):
        self.root, self.cpu_only, self.lines, self.runs = root, cpu_only, [], []

    def _add(self, stage, name, cmd, lane):
        out = os.path.join(self.root, stage, *([] if stage in FLAT else ['runs']), name + '.json')
        lane = 'cpu' if self.cpu_only else lane
        self.lines.append(f'{shlex.quote(out)} {lane} {cmd} --out {shlex.quote(out)}')
        self.runs.append((stage, name))

    def teacher(self, stage, g, t, task, m, lr, sched='cos', name=None, extra=''):
        name = name or f'{g}_{t}_{task}_{m}_lr{lr}'
        cmd = (f'{script("run_teacher.py")} --graph {g} --teacher {t} --task {task} --method {m} --lr {lr} '
               f'--epochs 2000 --sched {sched}{extra}')
        self._add(stage, name, cmd, 'cpu')

    def gff(self, stage, d, p, r, m, lr, lane, sched='cos', batch=0):
        b = f'_b{batch}' if batch else ''
        name = f'gmrf_{d}_p{p}_r{r}{b}_{m}_lr{lr}'
        cmd = (f'{script("run_gmrf.py")} --data {d} --patch {p} --radius {r} --method {m} --lr {lr} --epochs 2000 '
               f'--sched {sched}' + (f' --batch {batch}' if batch else ''))
        self._add(stage, name, cmd, lane)


def wave_teacher(J):
    for g, t in PROBLEMS:
        for task, methods in (('kl', FIRST + EPS16), ('volt', FIRST)):
            for m in methods:
                for lr in LRS11:
                    J.teacher('teacher_grid', g, t, task, m, lr)
        # first wave of final runs on a coarser grid (the tables take the best over both waves) and Ohm-N
        for task in ('kl', 'volt'):
            for m, lrs in (('adam', [0.01, 0.1]), ('adam_bt', [0.01, 0.1]), ('adam_clamp', [0.01, 0.1]),
                           ('kadam_d', [0.03, 0.1, 0.3]), ('logadam', [0.03, 0.1, 0.3])):
                for lr in lrs:
                    J.teacher('final_teacher', g, t, task, m, lr)
        for lr in (10.0, 100.0):
            J.teacher('final_teacher', g, t, 'kl', 'ours_ng3', lr)
        # second-order references (constant schedule: the line search sets the step length)
        for lr in (0.1, 1.0, 10.0):
            J.teacher('second', g, t, 'kl', 'lbfgs_bt', lr, sched='const')
        J.teacher('second', g, t, 'kl', 'newton_bt', 1.0, sched='const')
        # Fisher scoring with the constant step n and rho = 1/3; Ohm-N on the voltage objective
        J.teacher('scoring', g, t, 'kl', 'ours_ng3n', 1.0, sched='const', name=f'{g}_{t}_kl_ours_ng3n')
        for lr in (0.1, 1.0, 10.0):
            J.teacher('scoring', g, t, 'volt', 'ours_ng3', lr)
        # baselines with the Kirchhoff trust region; Ohm reruns that count the shortened steps
        for lr in LRS11:
            for m in ('adam_bt_tr', 'logadam_tr'):
                J.teacher('control', g, t, 'kl', m, lr)
            J.teacher('capstats', g, t, 'kl', 'kadam_d', lr)
    for g, t in MARGIN:
        for m in FIRST:
            for lr in LRS11:
                J.teacher('margin', g, t, 'kl', m, lr)
        for lr in (10.0, 100.0):
            J.teacher('margin', g, t, 'kl', 'ours_ng3', lr)
    for g, t in ABL_TEACH:
        for m in ABL:
            for lr in LRS11:
                J.teacher('ablation_grid', g, t, 'kl', m, lr, name=f'teach_{g}_{t}_kl_{m}_lr{lr}')
    for g, t in SWEEP:                        # the grid runs again, storing the learned and teacher conductances
        for m in FIRST:
            for lr in LRS8:
                J.teacher('lr_sweep', g, t, 'kl', m, lr, extra=' --save_w')


def wave_gff(J):
    for d, r in GFF16:
        for m in FIRST:
            for lr in LRS11:
                J.gff('gff_grid', d, 16, r, m, lr, 'cpu')
        for lr in (0.1, 1.0, 10.0):
            J.gff('second', d, 16, r, 'lbfgs_bt', lr, 'cpu', sched='const')
    for d, p, r in [(d, 16, r) for d, r in GFF16] + [(d, 32, r) for d, r in GFF32]:
        J.gff('final_gff', d, p, r, 'ours_ng3', 2.0, 'gpu')
    for stage, grid in GRID32.items():
        for d, r in GFF32:
            for m, lrs in grid.items():
                for lr in lrs:
                    J.gff(stage, d, 32, r, m, lr, 'gpu')
    for d, r in GFF32:                        # L-BFGS on 32 x 32 patches: the settings of the 16 x 16 runs (CPU)
        for lr in (0.1, 1.0, 10.0):
            J.gff('lbfgs32', d, 32, r, 'lbfgs_bt', lr, 'cpu', sched='const')
    for d in ('cifar10', 'svhn'):
        for m in ABL:
            for lr in LRS11:
                J.gff('ablation_grid', d, 16, 3.0, m, lr, 'cpu')


def wave_minibatch(J):
    for d, r in GFF16:
        for m in FIRST:
            for lr in LRS6:
                J.gff('final_minibatch', d, 16, r, m, lr, 'gpu', batch=4000)
        J.gff('final_minibatch', d, 16, r, 'ours_ng3', 2.0, 'gpu', batch=4000)
    for m in ABL:
        for lr in LRS6:
            J.gff('final_minibatch', 'svhn', 16, 3.0, m, lr, 'gpu', batch=4000)
    for lr in (0.1, 0.3, 1.0):               # Adam's epsilon 1e-16 is weaker than 1e-8 with minibatches (appendix)
        J.gff('final_minibatch_eps', 'svhn', 16, 3.0, 'adam_bt_e16', lr, 'gpu', batch=4000)


WAVES = {'teacher': wave_teacher, 'gff': wave_gff, 'minibatch': wave_minibatch}


def wanted_runs():
    """{(stage, name): wave} over the three waves (the runs that scripts/collect_results.py collects)"""
    out = {}
    for wave, fn in WAVES.items():
        J = Jobs('', False)
        fn(J)
        for key in J.runs:
            assert key not in out, key
            out[key] = wave
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wave', choices=list(WAVES) + ['all'])
    ap.add_argument('--root', default=None, help='output folder of the runs (default: $KIRCH_RUNS, else runs/)')
    ap.add_argument('--cpu_only', action='store_true', help='put every job in the cpu lane')
    a = ap.parse_args()
    root = os.path.abspath(runs_root(a.root))
    os.makedirs(root, exist_ok=True)
    for wave in (list(WAVES) if a.wave == 'all' else [a.wave]):
        J = Jobs(root, a.cpu_only)
        WAVES[wave](J)
        path = os.path.join(root, f'jobs_{wave}.txt')
        with open(path, 'w') as f:
            f.write('\n'.join(J.lines) + '\n')
        lanes = {l: sum(1 for x in J.lines if x.split(' ', 2)[1] == l) for l in ('cpu', 'gpu')}
        print(f'{path}: {len(J.lines)} runs ({lanes["cpu"]} cpu, {lanes["gpu"]} gpu)')


if __name__ == '__main__':
    main()
