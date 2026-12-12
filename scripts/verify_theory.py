#!/usr/bin/env python3
"""Numerical verification of the identities and inequalities proved in the theory appendices.

Every check runs in double precision on fixed random instances with signed weights. The script writes
results/verify_theory.json (all measured numbers) and analysis/output/verify_rows.tex and verify_macros.tex
(the rows of the table and the numbers of the appendix "Numerical Verification of the Theory").

    python3 scripts/verify_theory.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import itertools
import json
import numpy as np
import scipy.linalg as sla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(2027)


# --------------------------------------------------------------------------------------------- graphs
class Graph:
    """Graph with incidence matrix B (rows b_e = 1_{e+} - 1_{e-}), components, U and an orthonormal basis Q of U^perp."""

    def __init__(self, n, edges):
        self.n, self.E, self.m = n, [tuple(e) for e in edges], len(edges)
        self.B = np.zeros((self.m, n))
        for i, (a, b) in enumerate(self.E):
            self.B[i, a], self.B[i, b] = 1.0, -1.0
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in self.E:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        roots = sorted({find(i) for i in range(n)})
        self.c = len(roots)
        self.sizes = [sum(find(i) == r for i in range(n)) for r in roots]
        U = np.zeros((n, self.c))
        for j, r in enumerate(roots):
            idx = [i for i in range(n) if find(i) == r]
            U[idx, j] = 1.0 / np.sqrt(len(idx))
        self.PU = U @ U.T
        ev, V = np.linalg.eigh(np.eye(n) - self.PU)
        self.Q = V[:, ev > 0.5]

    def L(self, w):
        return self.B.T @ (w[:, None] * self.B)

    def Lp(self, w):
        return np.linalg.inv(self.L(w) + self.PU) - self.PU

    def Pi(self, w):
        return self.B @ self.Lp(w) @ self.B.T

    def R(self, w):
        return np.einsum('ij,jk,ik->i', self.B, self.Lp(w), self.B)

    def H(self, w):
        P = self.Pi(w)
        return P * P

    def lam_min(self, w):
        return np.linalg.eigvalsh(self.Q.T @ self.L(w) @ self.Q).min()

    def inK(self, w):
        return self.lam_min(w) > 0

    def logT(self, w):
        """log of the spanning-forest polynomial T_G(w) via the matrix-forest theorem."""
        s, ld = np.linalg.slogdet(self.Q.T @ self.L(w) @ self.Q)
        assert s > 0
        return ld - np.log(np.prod(self.sizes))

    def phi(self, w):
        return -self.logT(w)

    def lnorm(self, w, x):
        A = self.Lp(w) @ self.L(x)
        return np.sqrt(max(np.trace(A @ A), 0.0))

    def rel_spectrum(self, w, w2):
        """Eigenvalues of L(w2) relative to L(w) on U^perp."""
        A = self.Q.T @ self.L(w) @ self.Q
        C = np.linalg.inv(np.linalg.cholesky(A))
        return np.linalg.eigvalsh(C @ (self.Q.T @ self.L(w2) @ self.Q) @ C.T)


def random_connected(n, m):
    edges = set()
    order = rng.permutation(n)
    for i in range(1, n):
        a, b = order[i], order[rng.integers(i)]
        edges.add((min(a, b), max(a, b)))
    while len(edges) < m:
        a, b = rng.choice(n, 2, replace=False)
        edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def random_tree(n):
    order = rng.permutation(n)
    return [(order[rng.integers(i)], order[i]) for i in range(1, n)]


def complete(k, off=0):
    return [(off + i, off + j) for i in range(k) for j in range(i + 1, k)]


def signed_weights(g, n_neg, level=0.3, lo=0.1, hi=10.0):
    """Log-uniform positive weights, then n_neg cycle edges made negative at `level` of their stability limit."""
    w = np.exp(rng.uniform(np.log(lo), np.log(hi), g.m))
    cand = [e for e in range(g.m) if Graph(g.n, g.E[:e] + g.E[e + 1:]).c == g.c]
    for e in rng.choice(cand, n_neg, replace=False):
        w0 = w.copy()
        w0[e] = 0.0
        assert g.inK(w0)
        w[e] = -level / g.R(w0)[e]          # the limit is -1/R_e of the rest of the graph
    assert g.inK(w)
    return w


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# ------------------------------------------------------------------------------------------ instances
gA = Graph(12, random_connected(12, 30))
wA = signed_weights(gA, 4)
gB = Graph(15, random_tree(15))
wB = np.exp(rng.uniform(np.log(0.1), np.log(10.0), gB.m))
cyc = [(i, (i + 1) % 6) for i in range(6)] + [(0, 3), (1, 4)]
gC = Graph(11, cyc + complete(5, 6))
wC = signed_weights(gC, 3)
INST = {'A': (gA, wA), 'B': (gB, wB), 'C': (gC, wC)}
gS1 = Graph(6, random_connected(6, 10))
wS1 = signed_weights(gS1, 2)
gS2 = Graph(7, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (4, 5), (5, 6), (6, 4)])
wS2 = signed_weights(gS2, 1)
out = {'instances': {k: dict(n=g.n, m=g.m, c=g.c, neg=int((w < 0).sum())) for k, (g, w) in INST.items()}}
out['instances'].update({'S1': dict(n=6, m=10, c=1, neg=int((wS1 < 0).sum())),
                         'S2': dict(n=7, m=8, c=2, neg=int((wS2 < 0).sum()))})


# ------------------------------------------------------------------------------- 1-3 enumeration
def forests(g):
    """All maximal spanning forests (edge sets of size n - c without a cycle)."""
    res = []
    for F in itertools.combinations(range(g.m), g.n - g.c):
        parent = list(range(g.n))
        ok = True
        for e in F:
            a, b = g.E[e]
            while parent[a] != a:
                a = parent[a]
            while parent[b] != b:
                b = parent[b]
            if a == b:
                ok = False
                break
            parent[a] = b
        if ok:
            res.append(F)
    return res


err_mt, err_kf, err_tc, n_sub, n_forest = 0.0, 0.0, 0.0, 0, 0
for g, w in [(gS1, wS1), (gS2, wS2)]:
    Fs = forests(g)
    n_sub += len(list(itertools.combinations(range(g.m), g.n - g.c)))
    n_forest += len(Fs)
    wt = np.array([np.prod(w[list(F)]) for F in Fs])
    T = wt.sum()
    err_mt = max(err_mt, abs(T - np.exp(g.logT(w))) / abs(T))
    P = g.Pi(w)
    # Kirchhoff's formula  R_e = d_e T / T,  d_e T = sum over forests through e of the weight without e
    dT = np.array([sum(wt[i] / w[e] for i, F in enumerate(Fs) if e in F) for e in range(g.m)])
    err_kf = max(err_kf, rel(dT / T, g.R(w)))
    # transfer-current theorem  d_A T = T det Pi_AA  for every set A of two or three edges
    for k in (2, 3):
        lhs, rhs = [], []
        for A in itertools.combinations(range(g.m), k):
            lhs.append(sum(wt[i] / np.prod(w[list(A)]) for i, F in enumerate(Fs) if set(A) <= set(F)))
            rhs.append(T * np.linalg.det(P[np.ix_(A, A)]))
        err_tc = max(err_tc, rel(rhs, lhs))
out['matrix_forest'] = err_mt
out['kirchhoff_formula'] = err_kf
out['transfer_current'] = err_tc
out['enumerated'] = dict(subsets=n_sub, forests=n_forest)

# ------------------------------------------------------------------------- 4-9 potential and metric
h = 1e-30                                  # complex-step derivatives: f'(w)e = Im f(w + i h e) / h


def dlogdet_cs(g, w, x):
    """Complex-step derivative of log|det(Q^T L(w) Q)| along x, from the pivots of an LU factorization."""
    d = np.diag(sla.lu_factor(g.Q.T @ g.L(w + 1j * h * x) @ g.Q)[0])
    return np.sum(d.imag / d.real) / h


eg, eh, e3, efo, ehw, ebar, esc, eln = 0, 0, 0, 0, 0, 0, 0, 0
for g, w in INST.values():
    I_m = np.eye(g.m)
    # gradient  grad phi = -R,  phi = -log T_G
    cs = np.array([-dlogdet_cs(g, w, I_m[e]) for e in range(g.m)])
    eg = max(eg, rel(cs, -g.R(w)))
    # Hessian  = Pi o Pi  (complex step of -R)
    csH = np.column_stack([-g.R(w + 1j * h * I_m[f]).imag / h for f in range(g.m)])
    eh = max(eh, rel(csH, g.H(w)))
    # third derivative  = -2 Pi_ef Pi_fg Pi_ge  (complex step of H = Pi o Pi)
    P = g.Pi(w)
    third = -2 * np.einsum('ef,fg,ge->efg', P, P, P)
    cs3 = np.stack([g.H(w + 1j * h * I_m[k]).imag / h for k in range(g.m)], axis=2)
    e3 = max(e3, rel(cs3, third))
    # Foster  sum w_e R_e = n - c  and  H w = R
    efo = max(efo, abs(w @ g.R(w) - (g.n - g.c)) / (g.n - g.c))
    ehw = max(ehw, rel(g.H(w) @ w, g.R(w)))
    # barrier parameter  (D phi[x])^2 <= (n-c) D^2 phi[x,x]  (equality at x = w)  and
    # self-concordance  |D^3 phi[x,x,x]| <= 2 (D^2 phi[x,x])^{3/2}  (equality at coordinate directions)
    Hm, R = g.H(w), g.R(w)
    X = np.vstack([rng.standard_normal((400, g.m)), np.eye(g.m), w[None, :]])
    for x in X:
        q = x @ Hm @ x
        ebar = max(ebar, (R @ x) ** 2 / ((g.n - g.c) * q))
        A = g.Lp(w) @ g.L(x)
        esc = max(esc, abs(-2 * np.trace(A @ A @ A)) / (2 * q ** 1.5))
        eln = max(eln, abs(q - np.trace(A @ A)) / q)
out.update(gradient=eg, hessian=eh, third=e3, foster=efo, Hw=ehw, barrier_ratio=ebar, sc_ratio=esc,
           local_norm=eln, complex_step=h)

# ------------------------------------------------------------------------------------------ 10 Dikin
dik, dik_inK = 0.0, True
for g, w in INST.values():
    for r in (0.5, 0.9, 0.999):
        for x in np.vstack([rng.standard_normal((300, g.m)), rng.standard_cauchy((300, g.m)), np.eye(g.m)]):
            x = r * x / g.lnorm(w, x)
            dik_inK &= bool(g.inK(w + x))
            dik = max(dik, np.max(np.abs(g.rel_spectrum(w, w + x) - 1)) / r)
out['dikin_ratio'], out['dikin_inK'] = dik, dik_inK


# ------------------------------------------------------------------------------- 11 Ohm
def vadam(g, grad, w0, eta, T, rho=0.5, b1=0.9, b2=0.999, eps=1e-16):
    """Algorithm 1 with a constant step size; returns the iterates and the trust factors."""
    w, m, v = w0.copy(), np.zeros(g.m), np.zeros(g.m)
    W, C = [w.copy()], []
    for t in range(1, T + 1):
        R = g.R(w)
        gam = grad(w, t) / R
        m = b1 * m + (1 - b1) * gam
        v = b2 * v + (1 - b2) * gam ** 2
        u = -eta * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        x = u / R
        nx = g.lnorm(w, x)
        c = min(1.0, rho / nx) if nx > 0 else 1.0
        w = w + c * x
        W.append(w.copy())
        C.append(c)
    return W, C


def adversarial(g):
    G = rng.standard_cauchy((400, g.m)) * np.exp(rng.uniform(-6, 6, (400, 1)))
    spikes = rng.random(400) < 0.2
    for t in np.nonzero(spikes)[0]:
        G[t] = 0.0
        G[t, rng.integers(g.m)] = rng.choice([-1, 1]) * 10 ** rng.uniform(-3, 3)
    return lambda w, t: G[t - 1]


def cond_rel(g, w):
    ev = np.linalg.eigvalsh(g.Q.T @ g.L(w) @ g.Q)
    return ev.min() / ev.max()


# Random walks of the iterates drift toward the boundary, and float64 cannot resolve iterates whose
# Laplacian has relative smallest eigenvalue below about 1e-12; each run is checked while it stays above 1e-9.
lo, hi, steps, all_in, closest = np.inf, -np.inf, 0, True, 1.0
for name in ('A', 'C'):
    g, w0 = INST[name]
    for eta in (0.01, 0.1, 1.0, 10.0, 100.0):
        W, _ = vadam(g, adversarial(g), w0, eta, 400)
        for a, b in zip(W[:-1], W[1:]):
            if cond_rel(g, b) < 1e-9:
                break
            closest = min(closest, cond_rel(g, b))
            all_in &= bool(g.inK(b))
            s = g.rel_spectrum(a, b)
            lo, hi, steps = min(lo, s.min()), max(hi, s.max()), steps + 1
out['step_spectrum'] = dict(lo=lo, hi=hi, steps=steps, all_in_K=all_in, rho=0.5, closest=closest)

# ------------------------------------------------------------------------- 12 forest reduction
g, w0 = INST['B']
ehat = g.R(w0 * np.exp(rng.normal(0, 1, g.m)))
grad = lambda w, t: ehat - g.R(w)
W1, _ = vadam(g, grad, np.ones(g.m), 1.0, 200)
w, m, v, err_forest = np.ones(g.m), np.zeros(g.m), np.zeros(g.m), 0.0
for t in range(1, 201):                    # Adam on log w with the update w <- w o (1 + c u)
    gl = (ehat - g.R(w)) * w
    m = 0.9 * m + 0.1 * gl
    v = 0.999 * v + 0.001 * gl ** 2
    u = -1.0 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-16)
    w = w * (1 + min(1.0, 0.5 / np.linalg.norm(u)) * u)
    err_forest = max(err_forest, rel(w, W1[t]))
out['forest_reduction'] = err_forest
out['forest_R'] = rel(g.R(w0), 1 / w0)

# ------------------------------------------------------------------------------- 13 equivariance
g, wst = INST['A']
ehat = g.R(wst)
Wbase, _ = vadam(g, lambda w, t: ehat - g.R(w), np.ones(g.m), 0.1, 150)
pi, sg = rng.permutation(g.n), rng.permutation(g.m)
flip = rng.random(g.m) < 0.5
E2 = [None] * g.m
for i, (a, b) in enumerate(g.E):
    E2[sg[i]] = (pi[b], pi[a]) if flip[i] else (pi[a], pi[b])
g2 = Graph(g.n, E2)
eh2 = np.empty(g.m)
eh2[sg] = ehat
W2, _ = vadam(g2, lambda w, t: eh2 - g2.R(w), np.ones(g.m), 0.1, 150)
err_perm = max(rel(b[sg], a) for a, b in zip(Wbase, W2))
a_s = 3.7
W3, _ = vadam(g, lambda w, t: ehat / a_s - g.R(w), a_s * np.ones(g.m), 0.1, 150)
err_scale = max(rel(b / a_s, a) for a, b in zip(Wbase, W3))
out['equivariance'] = dict(relabel=err_perm, scale=err_scale)

# ----------------------------------------------------------------------------------- 14 barbells
eb = []
for k in (4, 8, 16):
    gk = Graph(2 * k, complete(k) + complete(k, k) + [(0, k)])
    for a, b in ((1.0, 1.0), (0.01, 100.0), (7.3, 0.2)):
        w = np.array([a] * (gk.m - 1) + [b])
        Hm, R = gk.H(w), gk.R(w)
        klog = np.linalg.cond(np.diag(w) @ Hm @ np.diag(w))
        kfr = np.linalg.cond(Hm / np.outer(R, R))
        eb.append(max(abs(klog / (k * k / 2) - 1), abs(kfr / k - 1)))
out['barbell'] = max(eb)


# -------------------------------------------------------------------- 15-16 likelihood and scoring
def sample(g, w, N):
    A = g.Q.T @ g.L(w) @ g.Q
    ev, V = np.linalg.eigh(A)
    Z = rng.standard_normal((N, A.shape[0]))
    return (Z / np.sqrt(ev)) @ V.T @ g.Q.T


def scoring(g, ehat, rho=1 / 3, iters=300):
    f = lambda w: w @ ehat - g.logT(w)
    w, lam, short = np.ones(g.m), [], 0
    f0 = f(w)
    for _ in range(iters):
        Hm = g.H(w)
        D = -np.linalg.solve(Hm, ehat - g.R(w))
        l = np.sqrt(D @ Hm @ D)
        lam.append(l)
        if l < 1e-14:
            break
        short += l > rho
        w = w + min(1.0, rho / l) * D
        assert g.inK(w)
    return w, np.array(lam), short, f0 - f(w)


emle, n_short, bound_short, qratio, runs = 0.0, [], [], 0.0, 0
for name, N in (('A', 200), ('A', 5000), ('C', 300), ('C', 5000)):
    g, wst = INST[name]
    X = sample(g, wst, N)
    ehat = np.mean((X @ g.B.T) ** 2, axis=0)
    w, lam, short, df = scoring(g, ehat)
    emle = max(emle, rel(g.R(w), ehat))
    n_short.append(int(short))
    bound_short.append(6 * df / (1 / 3) ** 2)
    for l0, l1 in zip(lam[:-1], lam[1:]):
        if 1e-4 < l0 <= 1 / 3:
            qratio = max(qratio, l1 / (l0 / (1 - l0)) ** 2)
    runs += 1
out['mle'] = emle
out['scoring'] = dict(shortened=n_short, bound=bound_short, quad_ratio=qratio, runs=runs)

# Fisher information = H / 2: covariance of the score 0.5 (R - (b_e^T x)^2), Monte Carlo
g, w = gS1, wS1
R, N, chunk = g.R(w), 4_000_000, 200_000
S1, S2 = np.zeros(g.m), np.zeros((g.m, g.m))
for _ in range(N // chunk):
    s = 0.5 * (R - (sample(g, w, chunk) @ g.B.T) ** 2)
    S1 += s.sum(0)
    S2 += s.T @ s
cov = S2 / N - np.outer(S1 / N, S1 / N)
out['fisher_mc'] = dict(rel_fro=float(np.linalg.norm(cov - g.H(w) / 2) / np.linalg.norm(g.H(w) / 2)), N=N)

# ------------------------------------------------------------------------------ 17 diffusions
g, w = INST['A']
ts = np.logspace(-3, 3, 61)
ev = np.linalg.eigvalsh(g.L(w))
inside = max(max(np.exp(-t * ev).max() for t in ts), max((1 / (1 + t * ev)).max() for t in ts))
neg = int(np.nonzero(w < 0)[0][0])
w0 = w.copy()
w0[neg] = 0.0
wo = w.copy()
wo[neg] = -1.05 / g.R(w0)[neg]               # 5% past the stability limit of this edge
evo = np.linalg.eigvalsh(g.L(wo))
assert not g.inK(wo)
outside_heat = min(np.exp(-t * evo).max() for t in ts)   # > 1 at every time
tau = 0.5 / abs(evo.min())
outside_res = (1 / (1 + tau * evo)).max()
out['diffusion'] = dict(inside_max=float(inside), outside_heat_min=float(outside_heat),
                        outside_res=float(outside_res), lam_min_out=float(evo.min()))

with open(os.path.join(ROOT, 'results', 'verify_theory.json'), 'w') as fh:
    json.dump(out, fh, indent=1, default=float)


# ------------------------------------------------------------------------------------------ table
def sci(x, d=1):
    if x == 0:
        return '$0$'
    e = int(np.floor(np.log10(abs(x))))
    mant = x / 10 ** e
    if round(mant, d) >= 10:
        mant, e = mant / 10, e + 1
    return f'${mant:.{d}f}\\cdot10^{{{e}}}$'


I = out['instances']
sc = out['scoring']
rows = [
    (r'$\Tg(w)=\sum_F\prod_{e\in F}w_e=\det(Q^\top\Lap(w)Q)/\prod_in_i$', r'\Cref{thm:c-matrix-forest}', r'S$_1$, S$_2$',
     sci(out['matrix_forest'])),
    (r'$\Res_e(w)=\partial_e\Tg(w)/\Tg(w)$', r'\Cref{cor:c2-kirchhoff-resistance}', r'S$_1$, S$_2$', sci(out['kirchhoff_formula'])),
    (r'$\partial_A\Tg(w)=\Tg(w)\det\Tr_{AA}(w)$, all $|A|\in\{2,3\}$', r'\Cref{thm:c2-transfer-current}', r'S$_1$, S$_2$',
     sci(out['transfer_current'])),
    (r'$\nabla\pot(w)=-\Res(w)$', r'\Cref{thm:main-cone}', 'A, B, C', sci(out['gradient'])),
    (r'$\nabla^2\pot(w)=\Tr(w)\circ\Tr(w)$', r'\Cref{thm:main-cone}', 'A, B, C', sci(out['hessian'])),
    (r'$\partial^3_{efg}\pot(w)=-2\Tr_{ef}\Tr_{fg}\Tr_{ge}$', r'\Cref{prop:c2-third}', 'A, B, C', sci(out['third'])),
    (r'$\sum_ew_e\Res_e=n-c$ and $\Hm(w)w=\Res(w)$', r'\Cref{prop:c2-foster}', 'A, B, C',
     sci(max(out['foster'], out['Hw']))),
    (r'$x^\top\Hm(w)x=\tr\bigl((\Lp\Lap(x))^2\bigr)$', r'Eq.~\eqref{eq:main-local-norm}', 'A, B, C', sci(out['local_norm'])),
    (r'$(D\pot[x])^2\le(n-c)\,D^2\pot[x,x]$', r'\Cref{lem:c2-sc-parameter}', 'A, B, C',
     f'ratio ${out["barrier_ratio"]:.6f}$'),
    (r'$|D^3\pot[x,x,x]|\le2(D^2\pot[x,x])^{3/2}$', r'\Cref{thm:c2-self-concordant}', 'A, B, C',
     f'ratio ${out["sc_ratio"]:.6f}$'),
    (r'$\gnorm{x}{w}=r\in(0,1)\Rightarrow$ spectrum of $\Lap(w)^+\Lap(w+x)$ in $[1-r,1+r]$', r'\Cref{thm:main-dikin}',
     'A, B, C', f'ratio ${out["dikin_ratio"]:.6f}$'),
    (r'every step: spectrum of $\Lap(w_t)^+\Lap(w_{t+1})$ in $[0.5,1.5]$', r'\Cref{thm:main-step}', 'A, C',
     f'$[{out["step_spectrum"]["lo"]:.6f},\\,{out["step_spectrum"]["hi"]:.6f}]$'),
    (r'on a forest, \our{} is Adam on $\log w$ with $w_{t+1}=w_t\circ(1+c_tu_t)$', r'\Cref{prop:main-forest}', 'B',
     sci(out['forest_reduction'])),
    (r'equivariance under relabelling, reorientation and scaling', r'\Cref{prop:main-equivariance}', 'A',
     sci(max(out['equivariance'].values()))),
    (r'barbell condition numbers $k^2/2$ (log) and $k$ (frame)', r'\Cref{prop:main-barbell}', r'$k=4,8,16$', sci(out['barbell'])),
    (r'maximum likelihood: $\Res(\hat w)=\hat e$', r'\Cref{thm:main-gff}', 'A, C', sci(out['mle'])),
    (r'Fisher information $\frac12\Hm(w)$', r'\Cref{prop:i-fisher}', r'S$_1$', sci(out['fisher_mc']['rel_fro']) + r'$^\dagger$'),
    (r'trust-region scoring: shortened steps $\le6\Delta f/\rho^2$; $\lambda_{k+1}\le(\lambda_k/(1-\lambda_k))^2$',
     r'\Cref{prop:main-scoring}', 'A, C',
     f'${max(sc["shortened"])}$ vs.\\ ${min(sc["bound"]):.0f}$; ratio ${sc["quad_ratio"]:.3f}$'),
    (r'$\opnorm{e^{-t\Lap(w)}}\le1$ for all $t$ iff $w\in\Kbar$', r'\Cref{thm:g-stability-iff}', 'A',
     f'${out["diffusion"]["inside_max"]:.6f}$ in $\\Kbar$; ${out["diffusion"]["outside_heat_min"]:.6f}$ outside'),
]
os.makedirs(os.path.join(ROOT, 'analysis', 'output'), exist_ok=True)
with open(os.path.join(ROOT, 'analysis', 'output', 'verify_rows.tex'), 'w') as fh:
    fh.write('% generated by figure_code/verify_theory.py\n')
    for a, b, c, d in rows:
        fh.write(f'{a} & {b} & {c} & {d} \\\\\n')
with open(os.path.join(ROOT, 'analysis', 'output', 'verify_macros.tex'), 'w') as fh:
    fh.write('% generated by figure_code/verify_theory.py\n')
    fh.write(f'\\newcommand{{\\VerifySteps}}{{{out["step_spectrum"]["steps"]:,}}}\n'.replace(',', '{,}'))
    fh.write(f'\\newcommand{{\\VerifyShort}}{{{max(sc["shortened"])}}}\n')
    fh.write(f'\\newcommand{{\\VerifyBound}}{{{min(sc["bound"]):.0f}}}\n')
    fh.write(f'\\newcommand{{\\VerifyQuad}}{{{sc["quad_ratio"]:.3f}}}\n')
print(json.dumps(out, indent=1, default=float))
