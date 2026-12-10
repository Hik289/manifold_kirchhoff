"""Transductive node classification with learned edge conductances (exploratory; not reported in the paper).

Model: logits = (I + L(w))^{-K} MLP(X), or label propagation (I + L(w))^{-K} Y with --model lp. The MLP (or the scale
of label propagation) is trained by Adam for every method, and the edge weights w by --method
(see variogramadam.make_edge_optimizer). The record holds the accuracies on the training, validation and test nodes
during training and the test accuracy at the best validation accuracy. Needs torch_geometric for the datasets
(experiments/data.py).

Example:
  python experiments/run_node.py --dataset cora --method kadam_d --lr 0.1 --epochs 500 --device cpu \\
      --out runs/node/cora_kadam_d.json
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import data_root
from variogramadam import GraphOps, make_edge_optimizer, OutsideCone
import data as D

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)
p.add_argument('--split', type=int, default=0)
p.add_argument('--method', required=True)
p.add_argument('--lr', type=float, default=0.01, help='edge-weight step size')
p.add_argument('--lr_mlp', type=float, default=0.01)
p.add_argument('--wd', type=float, default=5e-4)
p.add_argument('--hidden', type=int, default=64)
p.add_argument('--dropout', type=float, default=0.5)
p.add_argument('--K', type=int, default=1)
p.add_argument('--alpha', type=float, default=5.0, help='initial conductance scale')
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--eval_every', type=int, default=1)
p.add_argument('--device', default='cuda')
p.add_argument('--out', required=True)
p.add_argument('--sched', default='const', help='const|cos (edge optimizer step size)')
p.add_argument('--init_seed', type=int, default=0)
p.add_argument('--model', default='mlp', help='mlp: (I+L)^-K MLP(X); lp: (I+L)^-K Y_clamped (label propagation)')
p.add_argument('--data_root', default=None, help='data folder (default: $KIRCH_DATA, else data/)')
a = p.parse_args()

torch.manual_seed(a.init_seed); np.random.seed(a.init_seed)
dev = torch.device(a.device if torch.cuda.is_available() or a.device == 'cpu' else 'cpu')
dat = D.load(a.dataset, a.split, root=data_root(a.data_root))
X, y = dat['x'].to(dev), dat['y'].to(dev)
tr, va, te = dat['train'].to(dev), dat['val'].to(dev), dat['test'].to(dev)
ops = GraphOps(dat['src'], dat['dst'], dat['n'], device=dev)
deg = ops.deg.clamp_min(1)
w0 = a.alpha / torch.sqrt(deg[ops.src] * deg[ops.dst])
w = torch.nn.Parameter(w0.clone().to(torch.float64))
mlp = nn.Sequential(nn.Dropout(a.dropout), nn.Linear(X.shape[1], a.hidden), nn.ReLU(), nn.Dropout(a.dropout),
                    nn.Linear(a.hidden, dat['num_classes'])).to(dev)
opt = torch.optim.Adam(mlp.parameters(), lr=a.lr_mlp, weight_decay=a.wd)
eopt = make_edge_optimizer(a.method, ops, w, a.lr)


def set_lr(ep):
    """Cosine schedule of the edge step size over the epochs (--sched cos)."""
    if eopt is None or a.sched == 'const':
        return
    f = 0.5 * (1 + math.cos(math.pi * (ep - 1) / a.epochs))
    if hasattr(eopt, 'opt'):
        for gr in eopt.opt.param_groups:
            gr['lr'] = a.lr * f
    else:
        eopt.lr = a.lr * f


I = torch.eye(ops.n, dtype=torch.float64, device=dev)
C_ = dat['num_classes']
Yoh = F.one_hot(y, C_).to(torch.float64)
logscale = torch.nn.Parameter(torch.tensor(1.0, device=dev))
if a.model == 'lp':
    opt = torch.optim.Adam([logscale], lr=a.lr_mlp)
tr_idx = tr.nonzero().flatten()
gen = torch.Generator(device='cpu').manual_seed(12345)
clamp_mask = tr.clone(); target_mask = tr.clone()


def resample_partition():
    """Label propagation: split the training nodes at random into clamped nodes and target nodes."""
    global clamp_mask, target_mask
    perm = tr_idx[torch.randperm(tr_idx.numel(), generator=gen).to(dev)]
    h = perm.numel() // 2
    clamp_mask = torch.zeros_like(tr); clamp_mask[perm[:h]] = True
    target_mask = torch.zeros_like(tr); target_mask[perm[h:]] = True


def forward(train):
    if a.model == 'lp':
        cm = clamp_mask if train else tr
        H = Yoh * cm[:, None].to(torch.float64)
    else:
        mlp.train(train)
        H = mlp(X).to(torch.float64)
    A = I + ops.laplacian(w)
    if a.K == 1:
        Z = torch.linalg.solve(A, H)
    else:
        LU, piv = torch.linalg.lu_factor(A)
        Z = H
        for _ in range(a.K):
            Z = torch.linalg.lu_solve(LU, piv, Z)
    return Z


def acc(logits, mask):
    return float((logits[mask].argmax(1) == y[mask]).float().mean())


rec = dict(config=vars(a), n=ops.n, m=ops.m, ncomp=ops.ncomp, curve=[], done=False, diverged=False)
best = dict(val=-1, test=0, epoch=-1)
t0 = time.time()
status = 'ok'
for ep in range(1, a.epochs + 1):
    try:
        opt.zero_grad(); w.grad = None
        if a.model == 'lp':
            resample_partition()
        Z = forward(True)
        lmask = target_mask if a.model == 'lp' else tr
        loss = F.cross_entropy(Z[lmask].float(), y[lmask])
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        loss.backward()
        opt.step()
        info = {}
        if eopt is not None:
            g = w.grad.detach().clone() if w.grad is not None else torch.zeros_like(w)
            if not torch.isfinite(g).all():
                raise FloatingPointError('non-finite gradient')
            w.grad = None
            set_lr(ep)
            info = eopt.step(g)
        if ep % a.eval_every == 0 or ep == a.epochs:
            with torch.no_grad():
                Z = forward(False).float()
                if not torch.isfinite(Z).all():
                    raise FloatingPointError('non-finite logits')
                vl = float(F.cross_entropy(Z[va], y[va]))
                r = dict(epoch=ep, loss=float(loss), val_loss=vl, train=acc(Z, tr), val=acc(Z, va), test=acc(Z, te))
                if r['val'] > best['val'] or (r['val'] == best['val'] and vl < best.get('vl', 1e9)):
                    best = dict(val=r['val'], test=r['test'], epoch=ep, vl=vl)
                if ep % max(10, a.eval_every) == 0 or ep == a.epochs:
                    wn = w.detach()
                    r.update(wmin=float(wn.min()), wmax=float(wn.max()), neg=float((wn < 0).float().mean()),
                             mineig=ops.min_eig(wn) if (ops.n <= 1000 or ep % 500 == 0) else None, **{k: v for k, v in info.items()})
                    rec['curve'].append(r)
    except (OutsideCone, FloatingPointError, RuntimeError, torch.linalg.LinAlgError) as e:
        status = f'diverged at epoch {ep}: {type(e).__name__}: {str(e)[:200]}'
        rec['diverged'] = True
        break
rec.update(sec_per_epoch=(time.time() - t0) / max(1, ep), best_val=best['val'], test_at_best_val=best['test'], best_epoch=best['epoch'], status=status,
           seconds=time.time() - t0, final=rec['curve'][-1] if rec['curve'] else None, done=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(rec, open(a.out, 'w'))
print(json.dumps({k: rec[k] for k in ['best_val', 'test_at_best_val', 'best_epoch', 'status', 'seconds']}))
