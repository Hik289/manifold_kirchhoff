"""Teacher recovery: learn the conductances of a fixed graph from a teacher w_star in the Kirchhoff cone.

Tasks
  kl    Gaussian-free-field objective f(w) = (<w, R(w_star)> - log det(L(w) + P)) / n, whose unique minimizer is the
        teacher (2/n times the KL divergence from the teacher's field, up to a constant). The record stores the
        teacher's value fstar_teacher, so the gap is train - fstar_teacher.
  volt  voltage responses: fit L(w_star)^+ X for random current injections X (centred on every component) by the
        relative squared error of L(w)^+ X (nonconvex); test errors use fresh injections.
  resp  diffusion responses (I + L(w_star))^{-1} X (nonconvex least squares; exploratory).
  gmrf  maximum likelihood from 10 n samples of the teacher's field (exploratory).

Every run starts from the uniform conductances mean(|w_star|), takes --epochs full-batch steps and writes one JSON
record: the configuration, the curve (train and test objective, relative weight error werr and Thompson distance to
the teacher, every 10 epochs and at epochs 1-9), the final values, the status ('ok' or where it failed), and for the
optimizers that count them the shortened steps (cap_hits) and safeguard halvings (backtracks). A run stops when an
iterate leaves the Kirchhoff cone (OutsideCone) or the objective is not finite. Graphs and teachers: teacher_problems.py.

Example:
  python experiments/run_teacher.py --graph karate --teacher sgm4 --task kl --method kadam_d --lr 0.3 --sched cos \\
      --out runs/quick/karate_sgm4_kl_kadam_d_lr0.3.json
"""
import argparse, json, math, os, time

import numpy as np
import torch

from common import data_root
from variogramadam import GraphOps, make_edge_optimizer, OutsideCone
from teacher_problems import SEED, build_graph, make_teacher

p = argparse.ArgumentParser()
p.add_argument('--graph', required=True)
p.add_argument('--task', default='resp', help='kl | volt | resp | gmrf')
p.add_argument('--teacher', default='pos4', help='real | pos<k>: log-uniform over k decades | sgm<k>, sgn<k>: signed')
p.add_argument('--method', required=True)
p.add_argument('--lr', type=float, default=0.01)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--signals', type=int, default=0, help='0 = max(64, 2n)')
p.add_argument('--device', default='cpu')
p.add_argument('--out', required=True)
p.add_argument('--sched', default='const', help='const|cos (edge optimizer step size)')
p.add_argument('--save_w', action='store_true', help='store the final and the teacher conductances')
p.add_argument('--data_root', default=None, help='folder with matpower/case*.m (default: $KIRCH_DATA, else data/)')
a = p.parse_args()
dev = torch.device(a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
dt = torch.float64
rng = np.random.default_rng(SEED)

n, src, dst, real_w = build_graph(a.graph, rng, data_root(a.data_root))
ops = GraphOps(src, dst, n, device=dev)
m = ops.m
ws = make_teacher(ops, a.teacher, real_w, rng, dt, dev)
gen = torch.Generator(device='cpu').manual_seed(7)
if a.signals <= 0:
    a.signals = max(64, 2 * n)
I = torch.eye(n, dtype=dt, device=dev)
if a.task == 'resp':
    Xtr = torch.randn(n, a.signals, generator=gen, dtype=dt).to(dev)
    Xte = torch.randn(n, a.signals, generator=gen, dtype=dt).to(dev)
    Ytr = torch.linalg.solve(I + ops.laplacian(ws), Xtr)
    Yte = torch.linalg.solve(I + ops.laplacian(ws), Xte)

    def loss_fn(w, X, Y):
        Z = torch.linalg.solve(I + ops.laplacian(w), X)
        return ((Z - Y) ** 2).sum() / (Y ** 2).sum()
elif a.task == 'volt':
    # voltage responses to current injections: Y = L(w*)^+ X with X in the complement of the component indicators
    Xtr = torch.randn(n, a.signals, generator=gen, dtype=dt).to(dev); Xtr = Xtr - ops.P @ Xtr
    Xte = torch.randn(n, a.signals, generator=gen, dtype=dt).to(dev); Xte = Xte - ops.P @ Xte
    Ms = ops.green(ws) - ops.P
    Ytr, Yte = Ms @ Xtr, Ms @ Xte

    def loss_fn(w, X, Y):
        C, info = torch.linalg.cholesky_ex(ops.laplacian(w) + ops.P)
        if int(info) != 0:
            return torch.tensor(float('inf'), dtype=dt, device=dev)
        Z = torch.cholesky_solve(X, C)
        return ((Z - Y) ** 2).sum() / (Y ** 2).sum()
elif a.task == 'kl':
    # population objective: 2 KL( GFF(w*) || GFF(w) ) up to a constant = <w, R(w*)> - log det(L(w)+P); minimizer w*
    Rstar = ops.resistances(ws)

    def loss_fn(w, _=None, __=None):
        Lw = ops.laplacian(w)
        C, info = torch.linalg.cholesky_ex(Lw + ops.P)
        if int(info) != 0:
            return torch.tensor(float('inf'), dtype=dt, device=dev)
        return ((w * Rstar).sum() - 2 * torch.log(torch.diagonal(C)).sum()) / n
    Xtr = Ytr = Xte = Yte = None
    with torch.no_grad():
        fstar = float(loss_fn(ws))
elif a.task == 'gmrf':
    Ms = ops.green(ws) - ops.P            # L(w*)^+
    ev, U = torch.linalg.eigh(Ms)
    Cs = U * ev.clamp_min(0).sqrt()
    S = 10 * n
    Ztr = Cs @ torch.randn(n, S, generator=gen, dtype=dt).to(dev)
    Zte = Cs @ torch.randn(n, S, generator=gen, dtype=dt).to(dev)
    Str, Ste = Ztr @ Ztr.T / S, Zte @ Zte.T / S

    def loss_fn(w, Sx, _=None):
        Lw = ops.laplacian(w)
        C, info = torch.linalg.cholesky_ex(Lw + ops.P)
        if int(info) != 0:
            return torch.tensor(float('inf'), dtype=dt, device=dev)
        logdet = 2 * torch.log(torch.diagonal(C)).sum()
        return (-logdet + (Lw * Sx).sum()) / n
    Xtr, Ytr, Xte, Yte = Str, None, Ste, None
    with torch.no_grad():
        fstar = float(loss_fn(ws, Str))
else:
    raise ValueError(a.task)

w = torch.nn.Parameter(torch.full((m,), float(ws.abs().mean()), dtype=dt, device=dev))
with torch.no_grad():
    rec_teacher = dict(neg=int((ws < 0).sum()), lam_min_rel=float(torch.linalg.eigvalsh(ops.laplacian(ws) + ops.P).min()))
eopt = make_edge_optimizer(a.method, ops, w, a.lr)
if hasattr(eopt, 'loss_fn'):
    eopt.loss_fn = lambda v: float(loss_fn(v, Xtr, Ytr))
if a.method == 'newton_bt':
    eopt.scale = 1.0 / n            # the Hessian of the 1/n-scaled teacher objective is (Pi o Pi) / n
if a.method == 'ours_ng3n':
    eopt.lr = float(n)              # natural-gradient step of the 1/n-scaled objective = Fisher scoring step


def set_lr(ep):
    """Cosine schedule eta_t = eta (1 + cos(pi (t - 1) / T)) / 2 over the T = --epochs steps (--sched cos)."""
    if eopt is None or a.sched == 'const':
        return
    f = 0.5 * (1 + math.cos(math.pi * (ep - 1) / a.epochs))
    if hasattr(eopt, 'opt'):
        for gr in eopt.opt.param_groups:
            gr['lr'] = a.lr * f
    else:
        eopt.lr = a.lr * f


rec = dict(config=vars(a), n=n, m=m, teacher_info=rec_teacher, curve=[], done=False, diverged=False)
t0 = time.time(); status = 'ok'
with torch.no_grad():
    l0 = float(loss_fn(w, Xtr, Ytr))
for ep in range(1, a.epochs + 1):
    try:
        w.grad = None
        loss = loss_fn(w, Xtr, Ytr)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        loss.backward()
        g = w.grad.detach().clone(); w.grad = None
        set_lr(ep)
        eopt.step(g)
        if ep % 10 == 0 or ep == a.epochs or ep < 10:
            with torch.no_grad():
                te = float(loss_fn(w, Xte, Yte))
                werr = float((w - ws).norm() / ws.norm())
                th = ops.spectral_ratio(ws, w)
                r = dict(epoch=ep, train=float(loss), test=te, werr=werr, thompson=th)
                rec['curve'].append(r)
    except (OutsideCone, FloatingPointError, RuntimeError, torch.linalg.LinAlgError) as e:
        status = f'diverged at epoch {ep}: {type(e).__name__}: {str(e)[:200]}'
        rec['diverged'] = True
        break
fin = rec['curve'][-1] if rec['curve'] else {}
rec.update(status=status, seconds=time.time() - t0, final=fin, initial_train=l0, done=True)
if a.task in ('gmrf', 'kl'):
    rec['fstar_teacher'] = fstar
rec['cap_hits'] = getattr(eopt, 'cap_hits', None)
rec['backtracks'] = getattr(eopt, 'backtracks', None)
if a.save_w:
    rec['w_final'] = [float(x) for x in w.detach().cpu()]
    rec['w_teacher'] = [float(x) for x in ws.cpu()]
    rec['edges'] = [[int(u), int(v)] for u, v in zip(src, dst)]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(rec, open(a.out, 'w'))
print(json.dumps(dict(status=status, final=fin, seconds=rec['seconds'])))
