"""A minimal job queue for the job lists written by make_jobs.py.

Each line of a job list is '<out.json> <lane> <command>' with lane gpu or cpu, quoted as in a POSIX shell ('#' lines
are comments). The queue
runs at most K jobs at a time on every listed GPU and at most C jobs at a time on the CPU, appends --device cuda (with
CUDA_VISIBLE_DEVICES set to the GPU) or --device cpu to the command, limits every job to one BLAS thread, and appends
the output of a job to the path of its result with /runs/ replaced by /logs/ and .json by .log. Jobs whose result file
already exists with done=true are skipped, so an interrupted queue can simply be restarted.

usage: python experiments/jobqueue.py JOBS K C [GPUS]
  JOBS  job list, e.g. runs/jobs_teacher.txt
  K     concurrent jobs per GPU
  C     concurrent CPU jobs
  GPUS  comma-separated GPU indices (default: $CUDA_VISIBLE_DEVICES, else 0); 'none' runs every job on the CPU
"""
import json
import os
import shlex
import subprocess
import sys
import time


def read_jobs(path):
    jobs = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith('#'):
            tok = shlex.split(line)
            jobs.append((tok[0], tok[1], shlex.join(tok[2:])))
    return jobs


def done(out):
    try:
        return json.load(open(out)).get('done', False)
    except Exception:
        return False


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    jobs = read_jobs(sys.argv[1])
    K, C = int(sys.argv[2]), int(sys.argv[3])
    spec = sys.argv[4] if len(sys.argv) > 4 else os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    gpus = [] if spec in ('', 'none') else [g.strip() for g in spec.split(',') if g.strip()]
    if not gpus:                 # no GPU: every job runs on the CPU
        jobs = [(out, 'cpu', cmd) for out, _, cmd in jobs]
    pending = [j for j in jobs if not done(j[0])]
    print(f'{len(pending)} pending of {len(jobs)}', flush=True)
    running = {('gpu', g): [] for g in gpus}
    running[('cpu', None)] = []
    while pending or any(running.values()):
        for key in running:
            running[key] = [p for p in running[key] if p.poll() is None]
        for key in running:
            lane, gpu = key
            cap = K if lane == 'gpu' else C
            while len(running[key]) < cap:
                nxt = next((j for j in pending if j[1] == lane), None)
                if nxt is None:
                    break
                pending.remove(nxt)
                out, _, cmd = nxt
                log = out.replace('/runs/', '/logs/').replace('.json', '.log')
                os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
                os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
                env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
                if lane == 'gpu':
                    env['CUDA_VISIBLE_DEVICES'] = gpu
                    cmd = cmd + ' --device cuda'
                else:
                    env['CUDA_VISIBLE_DEVICES'] = ''
                    cmd = cmd + ' --device cpu'
                p = subprocess.Popen(cmd, shell=True, env=env, stdout=open(log, 'a'), stderr=subprocess.STDOUT)
                running[key].append(p)
                print(time.strftime('%H:%M:%S'), 'start', lane, gpu if gpu is not None else '', out, flush=True)
        time.sleep(5)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
