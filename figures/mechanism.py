"""Mechanism checks of the theory (writes results/mechanism.json; python figures/mechanism.py [spectral]):
(1) barbell graphs: iterations of gradient descent with the optimal constant step to reach a gap of 1e-10 on the
    Gaussian-free-field objective, in log-coordinates, in the resistance frame and in the Kirchhoff metric
    (Proposition 4.4: condition numbers k^2/2, k and 1);
(2) a path with teacher conductances spanning a dynamic range r: steps of raw and of frame sign descent to reach
    relative accuracy eps on every edge (Theorem 4.5);
(3) the largest change of the Laplacian in one step of VariogramAdam with and without the trust region."""
import os, sys, json, math
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('KIRCH_MECHANISM', os.path.join(HERE, '..', 'results', 'mechanism.json'))


def incidence(G):
    E = list(G.edges()); n = G.number_of_nodes(); B = np.zeros((len(E), n))
    for q, (i, j) in enumerate(E):
        B[q, i] = 1.0; B[q, j] = -1.0
    return B


def barbell_iterations(k, eps=1e-10, delta=0.3, max_it=200000):
    G = nx.convert_node_labels_to_integers(nx.barbell_graph(k, 0)); B = incidence(G); m, n = B.shape
    J = np.ones((n, n)) / n
    green = lambda w: np.linalg.inv(B.T @ (w[:, None] * B) + J) - J
    ws = np.ones(m)
    Rs = np.einsum('ij,jk,ik->i', B, green(ws), B)
    def f(w):
        s, ld = np.linalg.slogdet(B.T @ (w[:, None] * B) + J)
        return w @ Rs - ld if s > 0 else np.inf
    fstar = f(ws)
    Ps = B @ green(ws) @ B.T; Hs = Ps * Ps; rs = np.diag(Ps)
    rng = np.random.default_rng(3)
    z = rng.standard_normal(m); w0 = ws * np.exp(delta * z / np.abs(z).max())
    res = {}
    for name in ['log', 'frame', 'kirchhoff']:
        if name == 'log':
            A = ws[:, None] * Hs * ws[None, :]
        elif name == 'frame':
            A = Hs / np.outer(rs, rs)
        else:
            A = np.eye(m)
        ev = np.linalg.eigvalsh(A); eta = 2.0 / (ev[0] + ev[-1])
        w = w0.copy(); it = 0
        while f(w) - fstar > eps * abs(fstar) and it < max_it:
            M = green(w); P = B @ M @ B.T; R = np.diag(P); g = Rs - R
            if name == 'log':
                w = w * np.exp(-eta * w * g)
            elif name == 'frame':
                w = w - eta * g / R ** 2
            else:
                w = w - eta * np.linalg.solve(P * P, g)
            it += 1
        res[name] = dict(iterations=it, kappa=float(ev[-1] / ev[0]))
    return res


def sign_descent_steps(r, eps=0.05, m=24, which='raw'):
    """separable path objective w/w* - log w per edge; teachers log-spaced in [1, r]; start at the geometric mean.
    raw: the largest constant step that can reach relative accuracy eps on the smallest edge, eta = eps * w_min;
    frame: the multiplicative step of Theorem 4.5, eta = eps / (1 + eps)."""
    wstar = np.exp(np.linspace(0, np.log(r), m)); w = np.full(m, math.sqrt(r)); t = 0
    eta = eps * wstar.min() if which == 'raw' else eps / (1 + eps)
    done = np.abs(w - wstar) <= eps * wstar
    while not np.all(np.abs(w - wstar) <= eps * wstar) and t < 5 * 10 ** 7:
        g = np.sign(1 / wstar - 1 / w)
        if which == 'raw':
            # jump straight to the next step at which some edge changes direction (the sign stays constant until then)
            gap = np.where(g != 0, (w - wstar) / (g * eta), np.inf)
            k = int(max(1, np.floor(np.min(gap[gap > 0])) if np.any(gap > 0) else 1))
            w = w - k * eta * g; t += k
        else:
            w = w * (1 - eta * g); t += 1
    return t


def spectral_change(rho_name, lr):
    sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
    import torch
    import common  # noqa: F401  (makes the package importable from the source tree)
    from variogramadam import make_edge_optimizer
    from teacher_problems import problem
    n, _, _, ops, ws = problem('lesmis', 'sgm4')   # the planted model of run_teacher.py --graph lesmis --teacher sgm4
    Rstar = ops.resistances(ws)
    w = torch.nn.Parameter(torch.full((ops.m,), float(ws.abs().mean()), dtype=torch.float64))
    opt = make_edge_optimizer(rho_name, ops, w, lr)
    lo, hi = 1.0, 1.0; T = 2000
    for ep in range(1, T + 1):
        w.grad = None
        C = torch.linalg.cholesky(ops.laplacian(w) + ops.P)
        loss = ((w * Rstar).sum() - 2 * torch.log(torch.diagonal(C)).sum()) / n
        loss.backward(); g = w.grad.detach().clone(); w.grad = None
        for gr in ([opt.opt.param_groups] if hasattr(opt, 'opt') else []):
            pass
        opt.lr = lr * 0.5 * (1 + math.cos(math.pi * (ep - 1) / T))
        L0 = (ops.laplacian(w) + ops.P).detach().numpy()
        opt.step(g)
        L1 = (ops.laplacian(w) + ops.P).detach().numpy()
        ev = np.linalg.eigvals(np.linalg.solve(L0, L1)).real
        ev = np.sort(ev)
        lo, hi = min(lo, ev[0]), max(hi, ev[-1])
    return [float(lo), float(hi)]


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'spectral':
    out = json.load(open(OUT))
    out['spectral'] = {f'{name}_lr{lr}': spectral_change(name, lr) for name in ['kadam_d', 'kadam_rho1e9'] for lr in [1.0, 3.0, 10.0]}
    print('spectral', out['spectral'], flush=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    sys.exit(0)
if __name__ == '__main__':
    out = {}
    ks = [4, 6, 8, 12, 16, 24, 32]
    out['barbell'] = {str(k): barbell_iterations(k) for k in ks}
    print('barbell', {k: {c: v['iterations'] for c, v in d.items()} for k, d in out['barbell'].items()}, flush=True)
    rs = [10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6]
    out['range'] = {str(r): dict(raw=sign_descent_steps(r, which='raw'), frame=sign_descent_steps(r, which='frame')) for r in rs}
    print('range', out['range'], flush=True)
    out['spectral'] = {f'{name}_lr{lr}': spectral_change(name, lr) for name in ['kadam_d', 'kadam_rho1e9'] for lr in [1.0, 3.0, 10.0]}
    print('spectral', out['spectral'], flush=True)
    json.dump(out, open(OUT, 'w'), indent=1)
