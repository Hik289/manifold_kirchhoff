"""Gaussian free field (intrinsic GMRF) of image patches with learnable signed conductances.

Pixels are the nodes, and two pixels are joined when their distance is at most --radius. A patch x (mean removed) has
the density of the Gaussian free field with precision L(w) on the complement of the constants, whose negative
log-likelihood per patch (nats) is

    0.5 * ( <w, e_hat> - log det(L(w) + P) + (n - 1) log(2 pi) ),    e_hat_e = mean_s (x_s,i - x_s,j)^2.

Training starts from the maximum-likelihood uniform conductance (n - 1) / sum(e_hat) and takes --epochs epochs of
full-batch steps (--batch 0) or of minibatch steps (--batch B: ntrain // B steps per epoch on minibatches drawn without
replacement; the cosine schedule then runs over all steps). The record holds the training and test NLL per pixel and
the fraction of negative conductances every 10 epochs (and at epochs 1-9), the learned conductances, and the error of
inpainting a fixed random half of the pixels and the central block of side p/2 by the conditional mean of the learned
field (harmonic extension), relative to the energy of the missing pixels, with six example reconstructions. A failed
run has no final inpainting errors; its last_valid holds the epoch and the two inpainting errors of its last evaluated
iterate (the last point of its curve).

Data: grayscale patches of MNIST, Fashion-MNIST, CIFAR-10 or SVHN, read through torchvision from <data_root>/vision
(data_root: --data_root, else $KIRCH_DATA, else data/). The patches depend only on (data, patch, ntrain, ntest) and
are cached in <data_root>/cache after the first extraction.

Example:
  python experiments/run_gmrf.py --data svhn --patch 16 --radius 3 --method kadam_d --lr 0.3 --sched cos \\
      --out runs/gff_grid/runs/gmrf_svhn_p16_r3.0_kadam_d_lr0.3.json
"""
import argparse, json, math, os, time

import numpy as np
import torch

from common import data_root
from ohm import GraphOps, make_edge_optimizer, OutsideCone, pixel_graph

p = argparse.ArgumentParser()
p.add_argument('--data', required=True, help='mnist|fmnist|cifar10|svhn')
p.add_argument('--patch', type=int, default=8, help='patch side; >= image side means whole images downsampled to this side')
p.add_argument('--radius', type=float, default=2.0, help='pixel graph: connect pixels within this Euclidean distance')
p.add_argument('--ntrain', type=int, default=20000)
p.add_argument('--ntest', type=int, default=10000)
p.add_argument('--method', required=True)
p.add_argument('--lr', type=float, default=0.01)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--device', default='cpu')
p.add_argument('--out', required=True)
p.add_argument('--sched', default='const', help='const|cos (edge optimizer step size)')
p.add_argument('--batch', type=int, default=0, help='0: full batch; otherwise minibatches of this many training patches, one pass per epoch')
p.add_argument('--data_root', default=None, help='data folder (default: $KIRCH_DATA, else data/)')
a = p.parse_args()
dev = torch.device(a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
dt = torch.float64
ROOT = data_root(a.data_root)


def load_images(name, train):
    """Grayscale images in [0, 1] (N x H x W); colour images are converted with the ITU-R 601 luma weights."""
    import torchvision
    root = os.path.join(ROOT, 'vision')
    if name == 'mnist':
        ds = torchvision.datasets.MNIST(root, train=train, download=True); X = ds.data.numpy().astype(np.float64) / 255
    elif name == 'fmnist':
        ds = torchvision.datasets.FashionMNIST(root, train=train, download=True); X = ds.data.numpy().astype(np.float64) / 255
    elif name == 'cifar10':
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
        X = ds.data.astype(np.float64) / 255; X = X @ np.array([0.299, 0.587, 0.114])
    elif name == 'svhn':
        ds = torchvision.datasets.SVHN(root, split='train' if train else 'test', download=True)
        X = ds.data.astype(np.float64).transpose(0, 2, 3, 1) / 255; X = X @ np.array([0.299, 0.587, 0.114])
    else:
        raise ValueError(name)
    return X


def patches(X, k, N, rng):
    """N mean-centred k x k patches at random positions of random images (patches with standard deviation at most
    0.05, i.e. flat background, are skipped); k >= image side: whole images, downsampled by averaging to k x k."""
    H, W = X.shape[1], X.shape[2]
    if k >= H:  # whole images (optionally downsampled by averaging to k x k)
        f = H // k
        Xd = X[:, :f * k, :f * k].reshape(X.shape[0], k, f, k, f).mean((2, 4)) if f > 1 else X
        idx = rng.choice(X.shape[0], size=min(N, X.shape[0]), replace=False)
        P = Xd[idx].reshape(len(idx), -1)
        return P - P.mean(1, keepdims=True)
    out = []
    while len(out) < N:
        i = rng.integers(0, X.shape[0]); rr = rng.integers(0, H - k + 1); cc = rng.integers(0, W - k + 1)
        p = X[i, rr:rr + k, cc:cc + k].reshape(-1)
        if p.std() > 0.05:          # skip flat background patches
            out.append(p - p.mean())
    return np.stack(out)


rng = np.random.default_rng(20261207)
# the patches depend only on (data, patch, ntrain, ntest); they are cached after the first extraction
cache = os.path.join(ROOT, 'cache', f'patches_{a.data}_{a.patch}_{a.ntrain}_{a.ntest}.npz')
if os.path.exists(cache):
    z = np.load(cache); Ptr, Pte = z['Ptr'], z['Pte']
else:
    Ptr = patches(load_images(a.data, True), a.patch, a.ntrain, rng)
    Pte = patches(load_images(a.data, False), a.patch, a.ntest, rng)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + f'.{os.getpid()}.tmp.npz'
    np.savez(tmp, Ptr=Ptr, Pte=Pte); os.replace(tmp, cache)
scale = np.sqrt((Ptr ** 2).mean()); Ptr /= scale; Pte /= scale
k = a.patch
n, src, dst = pixel_graph(k, a.radius)
ops = GraphOps(src, dst, n, device=dev)
Etr = torch.tensor(((Ptr[:, src] - Ptr[:, dst]) ** 2).mean(0), dtype=dt, device=dev)
Ete = torch.tensor(((Pte[:, src] - Pte[:, dst]) ** 2).mean(0), dtype=dt, device=dev)
const = 0.5 * (n - 1) * math.log(2 * math.pi)


def nll(w, E):
    """Negative log-likelihood per patch for the edge energies E (+inf outside the cone)."""
    Lw = ops.laplacian(w)
    C, info = torch.linalg.cholesky_ex(Lw + ops.P)
    if int(info) != 0:
        return torch.tensor(float('inf'), dtype=dt, device=dev)
    return 0.5 * ((w * E).sum() - 2 * torch.log(torch.diagonal(C)).sum()) + const


# initial conductances: the best uniform conductance on the graph (closed form: c = (n-1)/sum(E))
c0 = (n - 1) / float(Etr.sum())
w = torch.nn.Parameter(torch.full((ops.m,), c0, dtype=dt, device=dev))
eopt = make_edge_optimizer(a.method, ops, w, a.lr)
if hasattr(eopt, 'loss_fn'):
    eopt.loss_fn = lambda v: float(nll(v, Etr))
if a.method == 'newton_bt':
    eopt.scale = 0.5              # Hessian of the per-patch negative log-likelihood is (Pi o Pi) / 2

rec = dict(config=vars(a), n=n, m=ops.m, curve=[], done=False, diverged=False)
t0 = time.time(); status = 'ok'
Dtr = torch.tensor((Ptr[:, src] - Ptr[:, dst]) ** 2, dtype=dt, device=dev) if a.batch > 0 else None
brng = np.random.default_rng(5)
nsteps = max(1, Ptr.shape[0] // a.batch) if a.batch > 0 else 1


def set_lr_step(k, total):
    """Cosine schedule eta_k = eta (1 + cos(pi (k - 1) / total)) / 2 over all steps (--sched cos)."""
    if eopt is None or a.sched == 'const':
        return
    f = 0.5 * (1 + math.cos(math.pi * (k - 1) / total))
    if hasattr(eopt, 'opt'):
        for gr in eopt.opt.param_groups:
            gr['lr'] = a.lr * f
    else:
        eopt.lr = a.lr * f


for ep in range(1, a.epochs + 1):
    try:
        perm = brng.permutation(Ptr.shape[0]) if a.batch > 0 else None
        for j in range(nsteps):
            Eb = Etr if a.batch <= 0 else Dtr[torch.as_tensor(perm[j * a.batch:(j + 1) * a.batch])].mean(0)
            w.grad = None
            loss = nll(w, Eb)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite loss')
            loss.backward()
            g = w.grad.detach().clone(); w.grad = None
            set_lr_step((ep - 1) * nsteps + j + 1, a.epochs * nsteps)
            eopt.step(g)
        if ep % 10 == 0 or ep == a.epochs or ep < 10:
            with torch.no_grad():
                te = float(nll(w, Ete)); tr = float(nll(w, Etr))
                rec['curve'].append(dict(epoch=ep, train=tr / n, test=te / n, neg=float((w < 0).float().mean())))
                w_last = w.detach().clone(); ep_last = ep
    except (OutsideCone, FloatingPointError, RuntimeError, torch.linalg.LinAlgError) as e:
        status = f'diverged at epoch {ep}: {type(e).__name__}: {str(e)[:200]}'
        rec['diverged'] = True
        break


def inpaint_mse(wv, P, mask):
    """Harmonic inpainting of the masked pixels with the learned field (conditional mean -L_MM^{-1} L_MO x_O), squared
    error relative to the energy of the missing pixels."""
    obs = ~mask
    Lw = ops.laplacian(wv.detach().to(dt)).cpu().numpy()
    Lmm = Lw[np.ix_(mask, mask)]; Lmo = Lw[np.ix_(mask, obs)]
    try:
        Xhat = -np.linalg.solve(Lmm, Lmo @ P[:, obs].T).T
    except np.linalg.LinAlgError:
        return float('nan')
    err = Xhat - P[:, mask]
    return float((err ** 2).mean() / (P[:, mask] ** 2).mean())


mrng = np.random.default_rng(99)
rand_mask = np.zeros(n, bool); rand_mask[mrng.choice(n, n // 2, replace=False)] = True
blk = np.zeros((k, k), bool); q = k // 4; blk[q:k - q, q:k - q] = True; block_mask = blk.reshape(-1)
if rec['diverged'] and rec['curve']:      # a failed run: inpainting at the last evaluated iterate
    rec['last_valid'] = dict(epoch=ep_last, inpaint_random=inpaint_mse(w_last, Pte, rand_mask),
                             inpaint_block=inpaint_mse(w_last, Pte, block_mask))
if not rec['diverged']:
    rec['inpaint_random'] = inpaint_mse(w, Pte, rand_mask)
    rec['inpaint_block'] = inpaint_mse(w, Pte, block_mask)
    # six example reconstructions of the central block
    try:
        Lw = ops.laplacian(w.detach().to(dt)).cpu().numpy(); obs = ~block_mask
        ex = Pte[:6].copy(); pred = ex.copy()
        pred[:, block_mask] = -np.linalg.solve(Lw[np.ix_(block_mask, block_mask)], Lw[np.ix_(block_mask, obs)] @ ex[:, obs].T).T
        rec['inpaint_examples'] = dict(true=np.round(ex, 4).tolist(), pred=np.round(pred, 4).tolist())
    except np.linalg.LinAlgError:
        pass
rec['w_final'] = [round(float(v), 6) for v in w.detach().cpu().tolist()]
rec['edges'] = [[int(i), int(j)] for i, j in zip(src.tolist(), dst.tolist())]
rec['patch'] = k
rec.update(status=status, seconds=time.time() - t0, final=rec['curve'][-1] if rec['curve'] else None, done=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(rec, open(a.out, 'w'))
print(json.dumps(dict(status=status, final=rec['final'], seconds=rec['seconds'])))
