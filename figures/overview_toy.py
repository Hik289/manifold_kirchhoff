#!/usr/bin/env python3
"""Toy problem of the overview figure (Figure 1 of the VariogramAdam paper) and a matplotlib preview of it.

    python3 figures/overview_toy.py [--check]

figures/fig_overview.py draws the paper's figure from this module in TikZ. Run directly, this module writes a
matplotlib preview, figures/output/fig1_overview_preview.pdf and .png (KIRCH_FIGURES to change the folder); with
--check it also writes a pixel-overlap report (text against lines/tiles, text against text) to the scratch
directory given by --scratch.

Layout: one row of five cards (signed edge weights -> effective resistances -> resistance frame -> Adam in the
frame -> spectral trust region), the next-iteration loop with the carried Adam state, one line of guarantees and
the colour legend; 6.75 in wide and at most 2.2 in tall.

Every tile, edge width, ellipse and arrow is computed from one toy problem (numpy, well under a second):

  graph      hexagon 0-1-2-3-4-5 plus the inscribed triangle (0,2),(2,4),(4,0): n = 6 nodes, m = 9 edges
  planted    w* = (1.6, w*_neg, 1.3, 2.0, 0.8, 1.2, 1.0, 1.5, 1.1) on the edge list EDGES below, with the
             negative edge e- = (1,2) at 70% of its stability limit: w*_neg = -0.7 / R_{e-}(G \\ e-; w*)
  objective  Gaussian free field f(w) = <w, R(w*)> - log det(L(w) + P_U), gradient g = R(w*) - R(w)
  optimizer  VariogramAdam exactly as Algorithm 1: eta = 0.4, beta = (0.9, 0.999), eps = 1e-16, rho = 0.5,
             w_0 = (mean |w*|) on every edge except w_0[e-] = -0.2; three steps, the figure shows t = 3
  raw Adam   Adam on the raw weights with the same step size and the same gradient history (eps = 1e-8)
  slice      the plane through w_t spanned by the VariogramAdam step c_t x_t and the raw-weight Adam step,
             drawn in resistance-frame coordinates at w_t (an orthonormal basis for <p,q> = sum_e R_e^2 p_e q_e);
             K = {L(w) + P_U positive definite} and {w >= 0} = {min_e w_e >= 0} on a grid;
             ellipse = {||x||_{w_t} <= rho}.

All guarantees drawn in the figure are asserted on these numbers (see check_numbers()).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
OUT_DIR = os.environ.get('KIRCH_FIGURES', os.path.join(HERE, 'output'))
OUT_PDF = os.path.join(OUT_DIR, 'fig1_overview_preview.pdf')
OUT_PNG = os.path.join(OUT_DIR, 'fig1_overview_preview.png')

# =====================================================================================================
# 1. Toy problem and VariogramAdam (numpy re-implementation of Algorithm 1)
# =====================================================================================================
N = 6
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 2), (2, 4), (4, 0)]
M = len(EDGES)
NEG = 1                                   # edge e- = (1,2) carries the negative conductance
BINC = np.zeros((M, N))
for _k, (_i, _j) in enumerate(EDGES):
    BINC[_k, _i], BINC[_k, _j] = 1.0, -1.0
PU = np.full((N, N), 1.0 / N)             # projector on the constants (the graph is connected)

ETA, BETA1, BETA2, EPS, RHO = 0.4, 0.9, 0.999, 1e-16, 0.5
EPS_EUCL = 1e-8
T_SHOW = 3
PLANTED_POS = np.array([1.6, 0.0, 1.3, 2.0, 0.8, 1.2, 1.0, 1.5, 1.1])
NEG_FRACTION = 0.7
W0_NEG = -0.2


def lap(w):
    return BINC.T @ (w[:, None] * BINC)


def chol_ok(w):
    try:
        np.linalg.cholesky(lap(w) + PU)
        return True
    except np.linalg.LinAlgError:
        return False


def green(w):
    """L^+ = (L + P_U)^{-1} - P_U, after a Cholesky test of L + P_U (raises outside the cone)."""
    C = np.linalg.cholesky(lap(w) + PU)
    Ci = np.linalg.inv(C)
    return Ci.T @ Ci - PU


def resistances(Lp):
    return np.einsum('ei,ij,ej->e', BINC, Lp, BINC)


def transfer(Lp):
    return BINC @ Lp @ BINC.T


def local_norm(Lp, x):
    """||x||_w = sqrt(tr((L^+ L(x))^2)) (Algorithm 1)."""
    X = Lp @ lap(x)
    return float(np.sqrt(max(np.trace(X @ X), 0.0)))


def stability_limit(w, e):
    """Effective conductance 1/R_e of the rest of the network between the endpoints of e."""
    w2 = w.copy()
    w2[e] = 0.0
    return 1.0 / resistances(green(w2))[e]


def planted():
    ws = PLANTED_POS.copy()
    lim = stability_limit(ws, NEG)
    ws[NEG] = -NEG_FRACTION * lim
    return ws, lim


def run_kirchhoff_adam(ws, w0, T, eta=ETA):
    Rstar = resistances(green(ws))
    w = w0.copy()
    m, v = np.zeros(M), np.zeros(M)
    mE, vE = np.zeros(M), np.zeros(M)
    hist = []
    for t in range(1, T + 1):
        Lp = green(w)                                 # one Cholesky factorization of L(w_t) + P_U
        R = resistances(Lp)                           # R_{t,e} = b_e^T L^+_t b_e
        g = Rstar - R                                 # gradient of the Gaussian-free-field objective
        gam = g / R                                   # frame gradient
        m_prev, v_prev = m.copy(), v.copy()
        m = BETA1 * m + (1 - BETA1) * gam
        v = BETA2 * v + (1 - BETA2) * gam ** 2
        mh, vh = m / (1 - BETA1 ** t), v / (1 - BETA2 ** t)
        u = -eta * mh / (np.sqrt(vh) + EPS)           # frame step
        x = u / R                                     # back to edge units
        nx = local_norm(Lp, x)
        c = min(1.0, RHO / nx)                        # Kirchhoff trust region
        mE = BETA1 * mE + (1 - BETA1) * g             # Euclidean Adam, same gradients and step size
        vE = BETA2 * vE + (1 - BETA2) * g ** 2
        dE = -eta * (mE / (1 - BETA1 ** t)) / (np.sqrt(vE / (1 - BETA2 ** t)) + EPS_EUCL)
        hist.append(dict(t=t, w=w.copy(), Lp=Lp, R=R, g=g, gam=gam, m=m.copy(), v=v.copy(),
                         m_prev=m_prev, v_prev=v_prev, u=u, x=x, nx=nx, c=c, dE=dE))
        w = w + c * x
    return hist, w, Rstar


def spectral_range(w0, w1):
    """Generalized eigenvalues of L(w1) with respect to L(w0) on the complement of the constants."""
    Q = np.linalg.qr(np.c_[np.ones(N), np.eye(N)[:, :N - 1]])[0][:, 1:]
    A0, A1 = Q.T @ lap(w0) @ Q, Q.T @ lap(w1) @ Q
    Ci = np.linalg.inv(np.linalg.cholesky(A0))
    ev = np.linalg.eigvalsh(Ci @ A1 @ Ci.T)
    return float(ev.min()), float(ev.max())


def boundary_fraction(w, d):
    """Fraction s of the step d at which w + s d meets the boundary of the cone (bisection), or None."""
    if chol_ok(w + d):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chol_ok(w + mid * d) else (lo, mid)
    return lo


def compute():
    ws, lim_star = planted()
    w0 = np.full(M, np.abs(ws).mean())
    w0[NEG] = W0_NEG
    hist, w_next, Rstar = run_kirchhoff_adam(ws, w0, T_SHOW)
    S = hist[-1]
    S['w_next'] = w_next
    S['Pi'] = transfer(S['Lp'])
    S['H'] = S['Pi'] ** 2
    S['step'] = S['c'] * S['x']
    S['sE'] = boundary_fraction(S['w'], S['dE'])  # where the raw-weight Adam step leaves the cone
    return dict(ws=ws, lim_star=lim_star, w0=w0, hist=hist, S=S, Rstar=Rstar)


def check_numbers(D, verbose=True):
    """Assert every statement that the figure draws, on the numbers that the figure draws."""
    ws, S, hist = D['ws'], D['S'], D['hist']
    w, Lp, R, H = S['w'], S['Lp'], S['R'], S['H']
    rep = []
    # planted model: signed, inside K, negative edge below its stability limit
    assert chol_ok(ws) and ws[NEG] < 0 and abs(ws[NEG]) < D['lim_star']
    rep.append('planted w* in K; |w*_neg| = %.4f < limit %.4f' % (abs(ws[NEG]), D['lim_star']))
    # w_t has a negative edge: it lies in K but not in {w >= 0}
    assert w[NEG] < 0 and (np.delete(w, NEG) > 0).all()
    # every iterate in K
    for h in hist:
        assert chol_ok(h['w'])
    assert chol_ok(S['w_next'])
    # Green's function is the pseudoinverse; resistances; Foster's theorem
    assert np.allclose(Lp, np.linalg.pinv(lap(w)), atol=1e-10)
    assert np.allclose(R, [BINC[e] @ Lp @ BINC[e] for e in range(M)])
    assert abs(w @ R - (N - 1)) < 1e-10
    # barrier: grad phi = -R, Hessian = Pi o Pi with diagonal R^2 (finite differences)
    phi = lambda z: -np.log(np.linalg.det(lap(z) + PU) / N)
    hstep = 1e-6
    fd = np.array([(phi(w + hstep * np.eye(M)[e]) - phi(w - hstep * np.eye(M)[e])) / (2 * hstep) for e in range(M)])
    assert np.allclose(fd, -R, atol=1e-6)
    fdH = np.array([(resistances(green(w - hstep * np.eye(M)[e])) - resistances(green(w + hstep * np.eye(M)[e])))
                    / (2 * hstep) for e in range(M)])
    assert np.allclose(fdH, H, atol=1e-5) and np.allclose(np.diag(H), R ** 2)
    # gradient of f is R(w*) - R(w)
    f = lambda z: z @ D['Rstar'] - np.log(np.linalg.det(lap(z) + PU))
    fdg = np.array([(f(w + hstep * np.eye(M)[e]) - f(w - hstep * np.eye(M)[e])) / (2 * hstep) for e in range(M)])
    assert np.allclose(fdg, S['g'], atol=1e-6)
    # frame identities and norm identity
    assert abs(S['g'] @ S['x'] - S['gam'] @ S['u']) < 1e-12
    assert abs(local_norm(Lp, S['x']) ** 2 - S['x'] @ H @ S['x']) < 1e-10
    # trust region and spectral guarantee
    assert S['c'] < 1 and abs(local_norm(Lp, S['step']) - RHO) < 1e-12
    lo, hi = spectral_range(w, S['w_next'])
    assert 1 - RHO <= lo and hi <= 1 + RHO
    for h, hn in zip(hist, [hh['w'] for hh in hist[1:]] + [S['w_next']]):
        a, b = spectral_range(h['w'], hn)
        assert 1 - RHO - 1e-12 <= a and b <= 1 + RHO + 1e-12
    rep.append('step t=%d: ||x_t|| = %.4f, c_t = %.4f, spectrum of L_t^{-1/2} L_{t+1} L_t^{-1/2} in [%.4f, %.4f]'
               % (S['t'], S['nx'], S['c'], lo, hi))
    # "w_t in K for every step size": 20 steps from w_0 with step sizes over five decades
    for eta in [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]:
        hh, wN, _ = run_kirchhoff_adam(ws, D['w0'], 20, eta=eta)
        for h, hn in zip(hh, [x_['w'] for x_ in hh[1:]] + [wN]):
            assert chol_ok(hn)
            a_, b_ = spectral_range(h['w'], hn)
            assert 1 - RHO - 1e-9 <= a_ and b_ <= 1 + RHO + 1e-9
    rep.append('step sizes 1e-2 .. 1e3, 20 steps each: every iterate in K, every step within [1-rho, 1+rho]')
    # the Euclidean step leaves the cone, the VariogramAdam step does not
    assert not chol_ok(w + S['dE'])
    sE = S['sE']
    lamE = np.linalg.eigvalsh(lap(w + S['dE']) + PU)[0]
    rep.append('raw-weight Adam step leaves K after %.3f of its length (lambda_min = %.4f); local length %.3f'
               % (sE, lamE, np.sqrt(S['dE'] @ H @ S['dE'])))
    assert chol_ok(w + S['step']) and chol_ok(w + S['x'])
    # forests: R_e = 1/w_e and the frame gradient is the gradient in log w
    rng = np.random.default_rng(1)
    tree = [0, 1, 2, 3, 4]                         # the path 0-1-2-3-4-5 is a spanning tree
    wt = rng.uniform(0.3, 3.0, size=len(tree))
    Bt = BINC[tree]
    Lt = Bt.T @ (wt[:, None] * Bt)
    Rt = np.einsum('ei,ij,ej->e', Bt, np.linalg.inv(Lt + PU) - PU, Bt)
    assert np.allclose(Rt, 1.0 / wt)
    rep.append('forest check: R_e = 1/w_e on a spanning tree (so gamma = g * w = df/dlog w)')
    if verbose:
        print('\n'.join('  [ok] ' + r for r in rep))
    return rep


def cross_check_repo(D):
    """Every number the figure draws, recomputed with the package (src/variogramadam): KAdam(diag=True) is
    Algorithm 1, EdgeAdam(mode='free') is Adam on the raw weights.  Returns the GraphOps object (None without torch)."""
    try:
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        import torch
        from variogramadam.graphops import GraphOps
        from variogramadam.optim import KAdam, EdgeAdam
    except Exception as exc:                       # pragma: no cover
        print('  [skip] repository cross-check (%s)' % exc)
        return None
    src = [i for i, _ in EDGES]
    dst = [j for _, j in EDGES]
    ops = GraphOps(src, dst, N)
    tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
    close = lambda a, b, tol=1e-12: np.allclose(np.asarray(a.detach() if hasattr(a, 'detach') else a), b,
                                                rtol=0, atol=tol)
    assert np.allclose(ops.P.numpy(), PU)
    Rstar = ops.resistances(tt(D['ws']))
    assert close(Rstar, D['Rstar'])
    wt = torch.nn.Parameter(tt(D['w0']))
    opt = KAdam(ops, wt, ETA, betas=(BETA1, BETA2), eps=EPS, rho=RHO, diag=True)
    wE = torch.nn.Parameter(tt(D['w0']))
    optE = EdgeAdam(ops, wE, ETA, mode='free', betas=(BETA1, BETA2), eps=EPS_EUCL)
    caps, m_old = 0, np.zeros(M)
    for h in D['hist']:
        t = h['t']
        w_ = wt.detach().clone()
        assert close(w_, h['w']) and ops.in_cone(w_)                         # w_t, edge widths of card 1
        assert close(ops.laplacian(w_), lap(h['w']))                         # L_t tile
        Mg = ops.green(w_)
        assert close(Mg - ops.P, h['Lp'], 1e-10)                             # L^+_t tile
        R_ = ops.resistances(w_, Mg)
        assert close(R_, h['R'], 1e-10)                                      # R_t column
        Pi = ops.transfer(w_, Mg)
        assert close(Pi * Pi, transfer(h['Lp']) ** 2, 1e-10)                 # H_t: Dikin ellipse of the slice
        g = Rstar - R_
        assert close(g, h['g'], 1e-10)                                       # g_t column
        info = opt.step(g)
        m_r, v_r = opt.m.numpy().copy(), opt.v.numpy().copy()
        assert close(m_r, h['m']) and close(v_r, h['v'])                     # m_t, v_t columns
        assert np.allclose((m_r - BETA1 * m_old) / (1 - BETA1), h['gam'], atol=1e-10)   # gamma_t column
        u_r = -ETA * (m_r / (1 - BETA1 ** t)) / (np.sqrt(v_r / (1 - BETA2 ** t)) + EPS)
        assert np.allclose(u_r, h['u'], atol=1e-12)                          # u_t column
        assert np.allclose(u_r / R_.numpy(), h['x'], atol=1e-10)             # x_t column
        d = (wt.detach() - w_).numpy()
        assert np.allclose(d, h['c'] * h['x'], atol=1e-12)                   # c_t x_t (the green arrow)
        caps += int(h['c'] < 1)
        assert info['cap'] == caps and info['bt'] == 0 and abs(info['r'] - min(h['nx'], RHO)) < 1e-12
        wE_old = wE.detach().clone()
        optE.step(g)
        assert np.allclose((wE.detach() - wE_old).numpy(), h['dE'], atol=1e-12)   # Adam's raw-weight step
        m_old = m_r
    S = D['S']
    assert close(wt.detach(), S['w_next'])
    assert ops.in_cone(tt(S['w'] + S['step'])) and ops.in_cone(tt(S['w'] + S['x']))
    assert not ops.in_cone(tt(S['w'] + S['dE']))
    print('  [ok] repository KAdam(diag=True) reproduces w_1..w_%d, L_t, L^+_t, R_t, g_t, gamma_t, m_t, v_t, u_t, '
          'x_t, c_t x_t, H_t (cap active at every step, no backtracking)' % (T_SHOW + 1))
    print('  [ok] repository EdgeAdam(mode=free), fed the same gradients, reproduces the raw-weight Adam steps')
    return ops


def cross_check_slice(ops, F, D, every=7):
    """Cone membership of the drawn slice agrees with the repository's Cholesky test (subsampled grid)."""
    if ops is None:
        return
    import torch
    SL, sl = slice_data(D['S']), F.slice
    X, Y, lam, Wmin = sl['X'], sl['Y'], sl['lam'], sl['Wmin']
    P = np.stack([X, Y], -1) @ chart_rotation()
    W = D['S']['w'][None, None, :] + P[..., :1] * SL['a'] + P[..., 1:] * SL['b']
    n_ = 0
    for i in range(0, X.shape[0], every):
        for j in range(0, X.shape[1], every):
            if abs(lam[i, j]) < 1e-6:
                continue
            assert ops.in_cone(torch.tensor(W[i, j])) == (lam[i, j] > 0)
            n_ += 1
    print('  [ok] slice: repository cone test agrees with the drawn region at %d grid points' % n_)


def slice_data(S, res=181):
    """Genuine 2-D slice of K through w_t containing both steps, in resistance-frame coordinates."""
    w, R, H = S['w'], S['R'], S['H']
    ip = lambda p, q: float((R * p) @ (R * q))
    a = S['step'] / np.sqrt(ip(S['step'], S['step']))
    d = S['dE']
    b = d - ip(d, a) * a
    b = b / np.sqrt(ip(b, b))
    co = lambda z: np.array([ip(z, a), ip(z, b)])
    pts = dict(step=co(S['step']), x=co(S['x']), dE=co(d))
    for k, z in [('step', S['step']), ('x', S['x']), ('dE', d)]:   # the plane contains the steps exactly
        assert np.allclose(pts[k][0] * a + pts[k][1] * b, z, atol=1e-12)
    Hab = np.array([[a @ H @ a, a @ H @ b], [b @ H @ a, b @ H @ b]])
    return dict(a=a, b=b, co=co, pts=pts, Hab=Hab)


def slice_grid(S, SL, xlim, ylim, rot, res=181):
    """lambda_min(L + P_U), min_e w_e and its argmin on a grid of the plotted window (plot coordinates =
    rot @ plane coordinates)."""
    xs = np.linspace(xlim[0], xlim[1], res)
    ys = np.linspace(ylim[0], ylim[1], int(res * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])) + 1)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y], -1) @ rot                     # back to plane coordinates (rot is orthogonal)
    W = S['w'][None, None, :] + P[..., :1] * SL['a'] + P[..., 1:] * SL['b']
    lam = np.linalg.eigvalsh(np.einsum('ei,xye,ej->xyij', BINC, W, BINC) + PU)[..., 0]
    return X, Y, lam, W.min(-1), W.argmin(-1)


# =====================================================================================================
# 2. Drawing primitives (all lengths in points: the axes spans the page with 1 data unit = 1 pt)
# =====================================================================================================
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, Ellipse  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.facecolor': 'white',
    'axes.unicode_minus': True,
    'path.simplify': False,
})

W_PT = 486.0                                    # ICML text width 6.75 in
PNG_DPI = 220                                   # preview resolution

# palette: VariogramAdam green and Adam pink as in the data figures (figures/style.py); one hue per kind of object
INK = '#1b1f24'
GREY = '#5c636d'
FLOW = '#4a586b'
KIND = {
    'cond': dict(main='#2f6fd0', dark='#1d4f9f', fill='#eef4fc', soft='#b9cff1', neg='#c62828'),
    'green': dict(main='#6d4cb7', dark='#4b2f88', fill='#f4f1fb', soft='#cfc2ea'),
    'grad': dict(main='#dd7415', dark='#a5520b', fill='#fdf4ea', soft='#f2cda6'),
    'adam': dict(main='#0f8585', dark='#0a5f5f', fill='#eaf6f5', soft='#a8d9d6'),
    'trust': dict(main='#0b8a3c', dark='#07662c', fill='#ebf6ee', soft='#a9d8b8'),
}
NEG_INK = '#c62828'                            # negative edge weight
KA = '#0b8a3c'                                 # VariogramAdam (style.COLOR['kadam_d'])
ADAM = '#cc79a7'                               # Adam on the raw weights (style.COLOR['adam'])
FAIL = '#be232d'                               # left the cone (style.FAILRED)
NAVY = '#0a0d2c'                               # boundary of the cone, as in Figure 2a (style.NAVY)
K_FILL = '#eaf2fb'                             # inside the cone, as in Figure 2a
NN_GREY = '#666666'                            # the orthant w >= 0, as in Figure 2a (style.GREY)
NN_FILL = '#d8e0ea'                            # the orthant w >= 0: a greyer tint of K_FILL, since it lies inside K
SLATE = '#6f7b8b'                              # negative entries of quantities other than edge weights

FS_TITLE, FS_SUB, FS_LABEL, FS_SHAPE, FS_EQ, FS_NOTE, FS_LEG, FS_OP = 8.0, 6.6, 7.6, 6.5, 7.0, 6.5, 6.5, 8.6
FS_SL, FS_SLN, FS_LINE, FS_G = 7.0, 6.5, 6.5, 6.7    # slice labels, slice notes, line label, guarantee line
FS_MIN = 6.5                                         # smallest admissible type size (pt, at scale 1)
NOTE_PREFIX = '@note@'
EDGE_LW_MAX = 2.5                       # line width (pt) of the largest |w_e|; widths are proportional to |w_e|
MV_GAP, ARW = 10.0, 13.0                # gap between the m_t and v_t tiles, length of the arrows of card 4


def mix(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple((1 - t) * a + t * b)


def shade(val, vmax, pos, neg, gamma=0.6, lo=0.07, hi=0.92):
    """Cell colour: white -> pos (val > 0) or neg (val < 0), intensity |val/vmax|^gamma."""
    t = min(abs(val) / vmax, 1.0) ** gamma if vmax > 0 else 0.0
    return mix('white', pos if val >= 0 else neg, lo + (hi - lo) * t)


class Fig:
    def __init__(self, height):
        self.H = height
        self.fig = plt.figure(figsize=(W_PT / 72, height / 72))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W_PT)
        self.ax.set_ylim(0, height)
        self.ax.set_axis_off()
        self.texts = []
        self.bg = []                           # background patches (fills may lie under text)
        self.bg_coll = []                      # background fill collections (regions of the slice)
        self.renderer = self.fig.canvas.get_renderer()

    # ---- text
    def text(self, x, y, s, size, color=INK, ha='center', va='baseline', weight='normal', style='normal',
             zorder=6, ax=None, **kw):
        ax = ax or self.ax
        t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                    zorder=zorder, **kw)
        self.texts.append(t)
        return t

    def width(self, s, size, weight='normal'):
        t = self.ax.text(0, 0, s, fontsize=size, fontweight=weight)
        bb = t.get_window_extent(self.renderer)
        t.remove()
        return bb.width * 72 / self.fig.dpi

    # ---- shapes
    def card(self, x, y, w, h, kind, lw=0.9, radius=4.0):
        k = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=%g' % radius,
                           fc=k['fill'], ec=k['main'], lw=lw, zorder=1)
        self.ax.add_patch(p)
        self.bg.append(p)
        return p

    def box(self, x, y, w, h, kind, radius=2.6, lw=0.55, fc='white'):
        k = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=%g' % radius,
                           fc=fc, ec=k['soft'], lw=lw, zorder=2)
        self.ax.add_patch(p)
        self.bg.append(p)
        return p

    def tile(self, x, y, vals, cw, ch, colors, border, grid_lw=0.4, border_lw=0.5, highlight=None):
        """Heatmap tile with its top-left corner at (x, y + rows*ch); vals is rows x cols."""
        vals = np.atleast_2d(vals)
        rows, cols = vals.shape
        top = y + rows * ch
        for i in range(rows):
            for j in range(cols):
                self.ax.add_patch(Rectangle((x + j * cw, top - (i + 1) * ch), cw, ch, fc=colors[i][j],
                                            ec='none', lw=0, zorder=3))
        for j in range(1, cols):
            self.ax.plot([x + j * cw] * 2, [y, top], color='white', lw=grid_lw, solid_capstyle='butt', zorder=3.2)
        for i in range(1, rows):
            self.ax.plot([x, x + cols * cw], [y + i * ch] * 2, color='white', lw=grid_lw, solid_capstyle='butt',
                         zorder=3.2)
        if highlight:
            for (i, j), col in highlight:
                self.ax.add_patch(Rectangle((x + j * cw, top - (i + 1) * ch), cw, ch, fc='none', ec=col,
                                            lw=0.75, zorder=3.6))
        self.ax.add_patch(Rectangle((x, y), cols * cw, rows * ch, fc='none', ec=border, lw=border_lw, zorder=3.5))

    def arrow(self, pts, color, lw=1.0, head=(3.4, 3.0), dash=None, zorder=4, ax=None):
        """Polyline arrow; the shaft stops under the head so that nothing protrudes at the tip."""
        ax = ax or self.ax
        pts = np.asarray(pts, float).copy()
        tip = pts[-1].copy()
        if head:
            dvec = tip - pts[-2]
            dvec /= np.linalg.norm(dvec)
            nrm = np.array([-dvec[1], dvec[0]])
            L, Bw = head
            base = tip - L * dvec
            pts[-1] = tip - 0.7 * L * dvec
            ax.add_patch(Polygon([tip, base + Bw / 2 * nrm, base - Bw / 2 * nrm], closed=True, fc=color,
                                 ec='none', zorder=zorder + 0.1))
        ln, = ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle='butt', solid_joinstyle='round',
                      zorder=zorder)
        if dash:
            ln.set_dashes(dash)
            ln.set_dash_capstyle('butt')
        return ln

    def segment(self, pts, color, lw=1.0, zorder=4, dash=None):
        pts = np.asarray(pts, float)
        ln, = self.ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle='butt',
                           solid_joinstyle='round', zorder=zorder)
        if dash:
            ln.set_dashes(dash)
        return ln


# =====================================================================================================
# 3. The figure
# =====================================================================================================
def vec_colors(v, kind, signed=True, vmax=None, gamma=0.6):
    k = KIND[kind]
    vmax = vmax or float(np.abs(v).max())
    neg = k.get('neg', SLATE)
    return [[shade(val, vmax, k['main'], neg, gamma=gamma)] for val in v]


def mat_colors(A, kind, signed=True, gamma=0.6):
    k = KIND[kind]
    vmax = float(np.abs(A).max())
    neg = k.get('neg', SLATE)
    return [[shade(val, vmax, k['main'], neg, gamma=gamma) for val in row] for row in A]


def build(D, out_pdf, out_png, scratch=None, check=False):
    S = D['S']
    w, R = S['w'], S['R']

    # ------------------------------------------------------------------ geometry constants (pt)
    PAD = 5.0                 # inner horizontal padding of a card
    GAP = 6.5                 # gap between neighbouring cards
    XL, XR = 6.6, W_PT - 6.6  # card area (the next-iteration loop runs in the outer margins)
    CW, CH = 8.6, 4.55        # column-tile cell (m = 9 rows)
    NC = 5.2                  # n x n tile cell
    GW, GRAD = 40.0, 16.0     # graph drawing: width and radius
    COLH = M * CH             # column-tile height
    H_TOP = 113.0             # card height
    Y_LEG, ROW_L, ROW_G, LOOP_GAP = 4.8, 10.6, 11.0, 10.5
    yg = Y_LEG + ROW_L        # guarantee line
    yl = yg + ROW_G           # next-iteration loop
    top_B = yl + LOOP_GAP     # bottom of the cards
    top_T = top_B + H_TOP
    HEIGHT = top_T + 1.6
    assert HEIGHT <= 2.2 * 72, 'figure taller than 2.2 in'
    F = Fig(HEIGHT)
    ax = F.ax

    y_title = top_T - 9.4
    y_sub = top_T - 17.4
    EQ_PITCH = 9.6
    box_bot = top_B + 3.2
    box_h = 2 * EQ_PITCH + 4.4
    # tile block (labels, tiles, shape labels) centred between the subtitles and the equation boxes
    blk_top, blk_bot = y_sub - 3.0, box_bot + box_h + 2.0
    blk_h = 5.6 + 4.0 + COLH + 7.6 + 1.0
    y_lab = blk_top - 0.5 * ((blk_top - blk_bot) - blk_h) - 5.6
    tile_top = y_lab - 4.0
    axis_y = tile_top - COLH / 2           # common vertical axis of all tiles and operators
    tile_bot = tile_top - COLH
    y_shape = tile_bot - 7.6

    # ------------------------------------------------------------------ texts of the cards (Algorithm 1 notation)
    T_ = r'^{\top}'
    titles = [
        ('cond', 'Signed edge weights', '(Kirchhoff cone $\\mathcal{K}$)'),
        ('green', 'Effective resistances', '(one Cholesky)'),
        ('grad', 'Resistance frame', '(diagonal metric)'),
        ('adam', 'Adam in the frame', '(state kept in frame units)'),
        ('trust', 'Spectral trust region', '(never leaves $\\mathcal{K}$)'),
    ]
    eqs = [
        [r'$L(w)={\sum}_{e}\, w_e\, b_e b_e' + T_ + r'$', r'$\mathcal{K}=\{w:\ L(w)\succ 0\ \mathrm{on}\ \mathcal{U}^{\perp}\!\}$'],
        [r'$L^{+}_t\leftarrow(L(w_t)+P_{\mathcal{U}})^{-1}-P_{\mathcal{U}}$', r'$R_{t,e}\leftarrow b_e' + T_ + r'L^{+}_t b_e$'],
        [r'$\gamma_t\leftarrow g_t\,/\,R_t$', NOTE_PREFIX + 'frame gradient'],
        [r'$u_t\leftarrow-\eta_t\,\hat m_t/(\sqrt{\hat v_t}+ϵ)$', r'$x_t\leftarrow u_t\,/\,R_t$'],
        [r'$c_t\leftarrow\min(1,\ \rho\,/\Vert x_t\Vert_{w_t})$', r'$w_{t+1}\leftarrow w_t+c_t\,x_t$'],
    ]
    # minimal widths: title, subtitle, equations (4.5 pt inside a box inset by 3 pt), tiles; card 5 takes the rest
    content = [GW + 7.0 + N * NC, N * NC + 16.0 + CW + 13.0, 3 * CW + 2 * 14.0, 4 * CW + MV_GAP + 2 * ARW, 100.0]
    need = []
    for (kind, ti, sub), eq, cw_ in zip(titles, eqs, content):
        we = max(F.width(e.replace(NOTE_PREFIX, ''), FS_NOTE if e.startswith(NOTE_PREFIX) else FS_EQ) for e in eq)
        need.append(max(F.width(ti, FS_TITLE, 'bold') + 2 * PAD, F.width(sub, FS_SUB) + 2 * PAD,
                        we + 2 * 3.0 + 2 * 4.5, cw_ + 2 * PAD))
    spare = (XR - XL) - sum(need) - 4 * GAP
    assert spare >= 0, 'cards need %.1f pt more than the text width' % -spare
    widths = need[:4] + [need[4] + spare]
    xs = [XL]
    for wd in widths[:-1]:
        xs.append(xs[-1] + wd + GAP)
    cards = [(x0, wd) for x0, wd in zip(xs, widths)]
    print('  card widths (pt): ' + ', '.join('%.1f' % wd for wd in widths))
    for (x0, wd), (kind, ti, sub) in zip(cards, titles):
        F.card(x0, top_B, wd, H_TOP, kind)
        F.text(x0 + PAD, y_title, ti, FS_TITLE, color=KIND[kind]['main'], ha='left', weight='bold')
        F.text(x0 + PAD, y_sub, sub, FS_SUB, color=GREY, ha='left')
    # equation boxes (bottom aligned)
    for (x0, wd), (kind, _, _), eq in zip(cards, titles, eqs):
        F.box(x0 + 3.0, box_bot, wd - 6.0, box_h, kind)
        for i, e in enumerate(eq):
            yy = box_bot + box_h - 2.2 - EQ_PITCH * (i + 0.5)
            if e.startswith(NOTE_PREFIX):
                F.text(x0 + wd / 2, yy, e[len(NOTE_PREFIX):], FS_NOTE, color=GREY, va='center_baseline')
            else:
                F.text(x0 + wd / 2, yy, e, FS_EQ, va='center_baseline')
    # flow arrows between the cards
    for (x0, wd), (x1, _) in zip(cards[:-1], cards[1:]):
        F.arrow([(x0 + wd + 0.5, axis_y), (x1 - 0.4, axis_y)], FLOW, lw=1.25, head=(3.4, 3.6))

    def label(xc, s, size=FS_LABEL, color=INK):
        F.text(xc, y_lab, s, size, color=color)

    def shape(xc, s):
        F.text(xc, y_shape, s, FS_SHAPE, color=GREY, style='italic')

    def col_tile(xc, vals, kind, lab, shp=r'$m\times 1$', gamma=0.6):
        F.tile(xc - CW / 2, tile_bot, np.asarray(vals)[:, None], CW, CH, vec_colors(vals, kind, gamma=gamma),
               KIND[kind]['dark'])
        label(xc, lab)
        if shp:
            shape(xc, shp)

    def op(xc, s, size=FS_OP, color=INK):
        F.text(xc, axis_y, s, size, color=color, va='center_baseline')

    # ---------------------------------------------------------- card 1: signed edge weights
    x0, wd = cards[0]
    inner = GW + 7.0 + N * NC
    gx0 = x0 + (wd - inner) / 2
    gcx, gcy = gx0 + GW / 2, axis_y - 1.0
    ang = np.deg2rad(90.0 - 60.0 * np.arange(N))     # node 0 on top; the negative edge (1,2) is the right side
    P = np.c_[gcx + GRAD * np.cos(ang), gcy + GRAD * np.sin(ang)]
    wmax = np.abs(w).max()
    for e, (i, j) in enumerate(EDGES):
        col = KIND['cond']['main'] if w[e] > 0 else NEG_INK
        ax.plot(*P[[i, j]].T, color=col, lw=EDGE_LW_MAX * abs(w[e]) / wmax, solid_capstyle='round', zorder=3)
    for p in P:
        ax.add_patch(Circle(p, 2.1, fc='white', ec='#3b4350', lw=0.6, zorder=3.4))
    i_, j_ = EDGES[NEG]                               # label the negative edge just outside the hexagon
    mid = 0.5 * (P[i_] + P[j_])
    nrm = (mid - np.array([gcx, gcy])) / np.linalg.norm(mid - np.array([gcx, gcy]))
    F.text(*(mid + 2.4 * nrm), r'$e^{-}$', FS_NOTE + 0.3, color=NEG_INK, ha='left', va='center_baseline')
    label(gcx, r'$w_t\in\mathcal{K}$')
    shape(gcx, r'$n=%d,\ m=%d$' % (N, M))
    lx = gx0 + GW + 7.0
    Lt = lap(w)
    F.tile(lx, axis_y - N * NC / 2, Lt, NC, NC, mat_colors(Lt, 'cond'), KIND['cond']['dark'])
    label(lx + N * NC / 2, r'$L_t=L(w_t)$')
    shape(lx + N * NC / 2, r'$n\times n$')

    # ---------------------------------------------------------- card 2: effective resistances
    x0, wd = cards[1]
    inner = N * NC + 16.0 + CW + 13.0
    px0 = x0 + (wd - inner) / 2
    Lp = S['Lp']
    F.tile(px0, axis_y - N * NC / 2, Lp, NC, NC, mat_colors(Lp, 'green'), KIND['green']['dark'])
    label(px0 + N * NC / 2, r'$L^{+}_t$')
    shape(px0 + N * NC / 2, r'$n\times n$')
    F.arrow([(px0 + N * NC + 2.5, axis_y), (px0 + N * NC + 13.5, axis_y)], KIND['green']['main'], lw=0.9,
            head=(3.0, 2.8))
    xr = px0 + N * NC + 16.0 + CW / 2
    col_tile(xr, R, 'green', r'$R_t$', gamma=0.55)
    yrow = tile_top - (NEG + 0.5) * CH                # row of the negative edge (the largest resistance)
    ax.add_patch(Polygon([(xr + CW / 2 + 1.0, yrow), (xr + CW / 2 + 4.0, yrow + 1.8), (xr + CW / 2 + 4.0, yrow - 1.8)],
                         closed=True, fc=NEG_INK, ec='none', zorder=4))
    F.text(xr + CW / 2 + 5.0, yrow, r'$e^{-}$', FS_NOTE + 0.3, color=NEG_INK, ha='left', va='center_baseline')
    assert int(np.argmax(R)) == NEG

    # ---------------------------------------------------------- card 3: resistance frame
    x0, wd = cards[2]
    inner = 3 * CW + 2 * 14.0
    cx = x0 + (wd - inner) / 2 + CW / 2
    col_tile(cx, S['g'], 'grad', r'$g_t$')
    op(cx + CW / 2 + 7.0, r'$\div$')
    col_tile(cx + CW + 14.0, R, 'green', r'$R_t$', gamma=0.55)
    op(cx + 1.5 * CW + 21.0, r'$=$')
    col_tile(cx + 2 * CW + 28.0, S['gam'], 'grad', r'$\gamma_t$')

    # ---------------------------------------------------------- card 4: Adam in the frame
    x0, wd = cards[3]
    inner = 4 * CW + MV_GAP + 2 * ARW
    cx = x0 + (wd - inner) / 2 + CW / 2
    xm_, xv_ = cx, cx + CW + MV_GAP
    col_tile(xm_, S['m'], 'adam', r'$m_t$')
    col_tile(xv_, S['v'], 'adam', r'$v_t$', gamma=0.5)
    xa = xv_ + CW / 2
    F.arrow([(xa + 2.0, axis_y), (xa + ARW - 2.0, axis_y)], KIND['adam']['main'], lw=0.9, head=(3.0, 2.8))
    cu = xa + ARW + CW / 2
    col_tile(cu, S['u'], 'adam', r'$u_t$')
    F.arrow([(cu + CW / 2 + 2.0, axis_y), (cu + CW / 2 + ARW - 2.0, axis_y)], KIND['trust']['main'], lw=0.9,
            head=(3.0, 2.8))
    col_tile(cu + CW + ARW, S['x'], 'trust', r'$x_t$')

    # ---------------------------------------------------------- card 5: spectral trust region (2-D slice)
    x0, wd = cards[4]
    pr = (x0 + PAD, box_bot + box_h + 3.0, wd - 2 * PAD, (y_sub - 4.0) - (box_bot + box_h + 3.0))
    draw_slice(F, D, pr)

    # ------------------------------------------------------------------ carried Adam state (frame units)
    c4x, c4w = cards[3]
    xu, xd = 0.5 * (xm_ + xv_) - 4.5, 0.5 * (xm_ + xv_) + 4.5
    F.arrow([(xu, yl), (xu, top_B - 0.5)], KIND['adam']['main'], lw=0.9, head=(3.0, 2.8))
    F.arrow([(xd, top_B - 0.5), (xd, yl + 0.5)], KIND['adam']['main'], lw=0.9, head=(3.0, 2.8))
    ymid = 0.5 * (yl + top_B) + 0.3
    F.text(xu - 2.0, ymid, r'$m_{t-1},v_{t-1}$', FS_NOTE, ha='right', va='center_baseline', color=KIND['adam']['dark'])
    F.text(xd + 2.0, ymid, r'$m_t,v_t$', FS_NOTE, ha='left', va='center_baseline', color=KIND['adam']['dark'])

    # ------------------------------------------------------------------ next iteration: back to card 1
    c5x, c5w = cards[4]
    c1x = cards[0][0]
    xr_, xl_ = W_PT - 2.4, 2.4
    lab = r'next iteration: $w_t\leftarrow w_{t+1}$,  $(m_{t-1},v_{t-1})\leftarrow(m_t,v_t)$'
    lw_ = F.width(lab, FS_NOTE + 0.2)
    xm = cards[1][0] + 0.5 * cards[1][1]            # under the second card, clear of the state arrows
    assert xm + lw_ / 2 + 6.0 < xu - F.width(r'$m_{t-1},v_{t-1}$', FS_NOTE) - 2.0
    F.segment([(c5x + c5w + 0.4, axis_y), (xr_, axis_y), (xr_, yl), (xm + lw_ / 2 + 3.0, yl)], FLOW, lw=0.9)
    F.arrow([(xm - lw_ / 2 - 3.0, yl), (xl_, yl), (xl_, axis_y), (c1x - 0.4, axis_y)], FLOW, lw=0.9, head=(3.2, 3.0))
    F.text(xm, yl, lab, FS_NOTE + 0.2, color=FLOW, va='center_baseline')

    # ------------------------------------------------------------------ guarantees (Section 4), one line
    draw_guarantees(F, yg)

    # ------------------------------------------------------------------ legend
    draw_legend(F, y=Y_LEG)

    # ------------------------------------------------------------------ output
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    F.fig.savefig(out_pdf, metadata={'Title': 'VariogramAdam: one step (Figure 1)', 'Creator': 'overview_toy.py'})
    F.fig.savefig(out_png, dpi=PNG_DPI)
    print('  figure %.1f x %.1f pt = %.3f x %.3f in' % (W_PT, HEIGHT, W_PT / 72, HEIGHT / 72))
    if check:
        overlap_report(F, scratch)
    plt.close(F.fig)
    return F


def draw_guarantees(F, y):
    """One line: what Section 4 proves about every step (the numbers of this figure are asserted in check_numbers)."""
    head = 'Guarantees'
    items = [r'$w_t\in\mathcal{K}$ for every step size', r'$(1-\rho)L_t\;⪯\;L_{t+1}\;⪯\;(1+\rho)L_t$',
             r'on forests: Adam on $\log w$', 'stationarity at Adam\u2019s rate']
    sep, gap = '\u00b7', 3.6
    wh = F.width(head, FS_G, 'bold')
    wi = [F.width(it, FS_G) for it in items]
    ws_ = F.width(sep, FS_G + 3.0, 'bold')
    total = wh + 6.0 + sum(wi) + (len(items) - 1) * (ws_ + 2 * gap)
    x = (W_PT - total) / 2
    F.box(x - 5.0, y - 5.0, total + 10.0, 10.0, 'trust', fc=KIND['trust']['fill'])
    F.text(x, y, head, FS_G, color=KIND['trust']['main'], ha='left', va='center_baseline', weight='bold')
    x += wh + 6.0
    for i, (it, wd) in enumerate(zip(items, wi)):
        if i:
            F.text(x + gap, y, sep, FS_G + 3.0, color=INK, ha='left', va='center_baseline', weight='bold')
            x += ws_ + 2 * gap
        F.text(x, y, it, FS_G, ha='left', va='center_baseline')
        x += wd


SLICE_ROT, SLICE_FLIP = 111.0, True    # chart orientation (an isometry of the frame chart): both steps point up,
                                       # w >= 0 lies to the left, no other face of w >= 0 enters the window
SL_LAB = {'w_t': (0.0, -3.0, 'center', 'top'), 'cx': (-3.6, 0.0, 'right', 'center'),
          'x_t': (2.4, 0.9, 'left', 'center')}
NN_LABEL = r'$w\geq 0$'
LINE_LABEL = r'$w_{e^{-}}\!=0$'


def chart_rotation():
    th = np.deg2rad(SLICE_ROT)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.diag([-1.0, 1.0]) @ rot if SLICE_FLIP else rot


def slice_window(F, pts, ell, foot, wpt, hpt):
    """Scale k (pt per frame unit) and limits of the window that shows w_t and its label, the Dikin ellipse,
    both steps with their labels and markers, and a label-sized piece of the set w >= 0, as large as possible."""
    nf = foot / np.linalg.norm(foot)
    lx = F.width(r'$x_t$', FS_SL)
    gw, gh = F.width(NN_LABEL, FS_SLN) + 3.0, FS_SLN + 2.0
    k = 30.0
    for _ in range(25):
        q = [np.zeros(2), np.array([0.0, -9.5 / k])]
        q += list(ell.T)
        q += [pts['x'] + np.array([(2.4 + lx) / k, 0.0]), pts['x'] + np.array([0.0, 3.5 / k])]
        q += [pts['dE'] + np.array([sx, sy]) * 3.4 / k for sx in (-1, 1) for sy in (-1, 1)]
        hx, hy = gw / 2 / k, gh / 2 / k
        c = foot + nf * (abs(nf[0]) * hx + abs(nf[1]) * hy + 1.5 / k)
        q += [c + np.array([sx * hx, sy * hy]) for sx in (-1, 1) for sy in (-1, 1)]
        q = np.array(q)
        lo, hi = q.min(0) - 2.5 / k, q.max(0) + 2.5 / k
        k = min(wpt / (hi[0] - lo[0]), hpt / (hi[1] - lo[1]))
    cx, cy = 0.5 * (lo + hi)
    return k, (cx - wpt / 2 / k, cx + wpt / 2 / k), (cy - hpt / 2 / k, cy + hpt / 2 / k)


def draw_slice(F, D, rect):
    """Card 5: the genuine slice of K through w_t that contains both steps (resistance-frame chart), with the
    nonnegative weights {w >= 0}, the Dikin ellipse, the VariogramAdam step and Adam's raw-weight step."""
    S = D['S']
    SL = slice_data(S)
    x0, y0, wpt, hpt = rect
    rot = chart_rotation()
    pts = {kk: rot @ v for kk, v in SL['pts'].items()}
    ev, V = np.linalg.eigh(SL['Hab'])
    tt = np.linspace(0, 2 * np.pi, 361)
    ell = rot @ (V @ (np.vstack([np.cos(tt), np.sin(tt)]) * (RHO / np.sqrt(ev))[:, None]))
    Ach = np.c_[SL['a'], SL['b']] @ rot.T            # chart coordinates -> change of the edge weights
    gneg = Ach[NEG]
    foot = -S['w'][NEG] / (gneg @ gneg) * gneg       # nearest point of the line w_{e-} = 0
    k, xlim, ylim = slice_window(F, pts, ell, foot, wpt, hpt)
    X, Y, lam, Wmin, Warg = slice_grid(S, SL, xlim, ylim, rot, res=241)
    axs = F.fig.add_axes((x0 / W_PT, y0 / F.H, wpt / W_PT, hpt / F.H))
    axs.set_xlim(*xlim)
    axs.set_ylim(*ylim)
    axs.set_axis_off()
    # what the slice claims, checked on its own grid
    for z in [pts['dE'], pts['x'], pts['step']]:
        assert xlim[0] < z[0] < xlim[1] and ylim[0] < z[1] < ylim[1]
    assert ell[0].min() > xlim[0] and ell[0].max() < xlim[1] and ell[1].min() > ylim[0] and ell[1].max() < ylim[1]
    nn = Wmin > 0
    assert nn.sum() > 50 and (lam[nn] > 0).all()        # {w > 0} is visible and lies inside K
    assert (Warg[np.abs(Wmin) < 0.03] == NEG).all()      # in this window w >= 0 is cut off by w_{e-} = 0 alone
    assert (lam > 0).any() and (lam < 0).any()
    # regions: outside K (failure band), K, w >= 0; boundaries
    r2 = 2.0 / k
    win = ((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0])
    bgp = FancyBboxPatch(*win, boxstyle='round,pad=0,rounding_size=%g' % r2, fc='white', ec='none', zorder=0.5,
                         transform=axs.transData)
    axs.add_patch(bgp)
    F.bg.append(bgp)
    fills = [axs.contourf(X, Y, lam, levels=[0, lam.max() + 1], colors=[K_FILL], zorder=1),
             axs.contourf(X, Y, Wmin, levels=[0, Wmin.max() + 1], colors=[NN_FILL], zorder=1.2)]
    for cs_ in fills:
        for coll in cs_.collections:
            coll.set_clip_path(bgp)
            F.bg_coll.append(coll)
    csK = axs.contour(X, Y, lam, levels=[0], colors=[NAVY], linewidths=0.9, zorder=2)
    csN = axs.contour(X, Y, Wmin, levels=[0], colors=[NN_GREY], linewidths=0.7, zorder=2.1)
    for coll in csN.collections:
        coll.set_linestyle((0, (3.0, 2.0)))
    for cs_ in (csK, csN):
        for coll in cs_.collections:
            coll.set_clip_path(bgp)
    frame = FancyBboxPatch(*win, boxstyle='round,pad=0,rounding_size=%g' % r2, fc='none', ec=KIND['trust']['soft'],
                           lw=0.6, zorder=6, transform=axs.transData)
    axs.add_patch(frame)
    # Dikin ellipse {||x||_{w_t} <= rho}
    ep = Polygon(ell.T, closed=True, fc=mix('white', KA, 0.16), ec=KA, lw=0.8, ls=(0, (2.6, 1.4)), zorder=3)
    axs.add_patch(ep)
    F.bg.append(ep)
    # Adam on the raw weights: one straight step that ends outside K, marked with the failure cross (Figure 2a)
    axs.plot([0, pts['dE'][0]], [0, pts['dE'][1]], color=ADAM, lw=1.15, solid_capstyle='butt', zorder=4.5)
    axs.plot(*pts['dE'], marker='x', color=FAIL, ms=4.8, mew=1.3, zorder=5)
    # VariogramAdam: capped step c_t x_t (solid arrow, ends on the ellipse), rest of the uncapped x_t (dotted)
    axs.plot([pts['step'][0], pts['x'][0]], [pts['step'][1], pts['x'][1]], color=KA, lw=0.85,
             ls=(0, (0.9, 1.3)), zorder=4)
    axs.plot(*pts['x'], marker='o', ms=2.2, mfc='white', mec=KA, mew=0.6, zorder=4.2)
    F.arrow([(0, 0), tuple(pts['step'])], KA, lw=1.3, head=(3.8 / k, 3.4 / k), ax=axs, zorder=5)
    axs.plot(0, 0, 'o', color=INK, ms=2.7, zorder=6)
    F.slice = dict(ax=axs, pts=pts, k=k, xlim=xlim, ylim=ylim, ell=ell, X=X, Y=Y, lam=lam, Wmin=Wmin)
    # labels at fixed offsets (pt)
    o = lambda dx, dy: np.array([dx, dy]) / k
    placed = []
    for key, base, s_, fs, col in [('w_t', np.zeros(2), r'$w_t$', FS_SL, INK),
                                   ('cx', 0.5 * pts['step'], r'$c_t x_t$', FS_SL - 0.2, KA),
                                   ('x_t', pts['x'], r'$x_t$', FS_SL - 0.2, KA)]:
        dx, dy, ha, va = SL_LAB[key]
        placed.append(F.text(*(base + o(dx, dy)), s_, fs, ha=ha, va=va, color=col, ax=axs))
    # occupied grid points: steps, cross, ellipse, labels (with a margin)
    mg = 1.3 / k

    def seg_dist(p0, p1):
        d = p1 - p0
        tq = np.clip(((X - p0[0]) * d[0] + (Y - p0[1]) * d[1]) / (d @ d), 0.0, 1.0)
        return np.hypot(X - p0[0] - tq * d[0], Y - p0[1] - tq * d[1])

    busy = (seg_dist(np.zeros(2), pts['dE']) < 0.6 / k + mg) | (seg_dist(np.zeros(2), pts['x']) < 0.7 / k + mg)
    busy |= np.hypot(X - pts['dE'][0], Y - pts['dE'][1]) < 2.6 / k + mg
    Hc = rot @ SL['Hab'] @ rot.T
    qf = np.sqrt(np.maximum(Hc[0, 0] * X ** 2 + 2 * Hc[0, 1] * X * Y + Hc[1, 1] * Y ** 2, 0.0))
    busy |= qf <= RHO * (1.0 + (0.4 / k + mg) / (RHO / np.sqrt(ev.max())))
    rend = F.renderer

    def occupy(t):
        bb = t.get_window_extent(rend).transformed(axs.transData.inverted())
        return (X >= bb.x0 - mg) & (X <= bb.x1 + mg) & (Y >= bb.y0 - mg) & (Y <= bb.y1 + mg)

    for t in placed:
        busy |= occupy(t)
    # region labels: K inside the cone but outside w >= 0, the boundary label outside, w >= 0 inside its region
    jobs = [(r'$\mathcal{K}$', FS_LABEL, (lam > 0) & (Wmin < 0), (0.97, 0.03), NAVY),
            (r'$\partial\mathcal{K}$', FS_SLN + 0.4, lam < 0, (0.99, 0.97), NAVY),
            (NN_LABEL, FS_SLN, nn, (0.0, 0.0), NN_GREY)]
    for s_, fs, ok, prefer, col in jobs:
        pos = spot(F, axs, k, X, Y, ok & ~busy, s_, fs, prefer)
        assert pos is not None, 'no free spot for %s' % s_
        busy |= occupy(F.text(*pos, s_, fs, ha='center', va='center', color=col, ax=axs))
    # the boundary of w >= 0 in this window is the line w_{e-} = 0 (asserted above): label it, horizontally,
    # on the side of K and as high as possible
    assert gneg[0] < 0                                # the orthant lies to the left, K to the right of the line
    x_line = lambda y: (-S['w'][NEG] - gneg[1] * y) / gneg[0]
    tq = F.text(0.0, 0.0, LINE_LABEL, FS_LINE, ha='left', va='center', color=NN_GREY, ax=axs)
    bb0 = tq.get_window_extent(rend).transformed(axs.transData.inverted())
    tq.remove()
    F.texts.remove(tq)
    hl, wl = bb0.height, bb0.width
    pos = None
    for yc in np.linspace(ylim[1] - hl / 2 - 2.0 / k, ylim[0] + hl / 2 + 2.0 / k, 80):
        xl0 = max(x_line(yc - hl / 2), x_line(yc + hl / 2)) + 1.8 / k
        if xl0 + wl > xlim[1] - 2.0 / k:
            continue
        box = (X >= xl0 - mg) & (X <= xl0 + wl + mg) & (Y >= yc - hl / 2 - mg) & (Y <= yc + hl / 2 + mg)
        if (busy & box).any() or not (lam[box] > 0).all():
            continue
        pos = (xl0, yc)
        break
    assert pos is not None, 'no place for the label of w_{e-} = 0'
    busy |= occupy(F.text(*pos, LINE_LABEL, FS_LINE, ha='left', va='center', color=NN_GREY, ax=axs))


def spot(F, axs, k, X, Y, good, s, size, prefer, margin=1.2):
    """Centre of a text box of string s (size pt, plus margin) that covers only grid points where `good` holds,
    as close as possible to `prefer` (fractions of the window); None if there is none."""
    tw = (F.width(s, size) + 2 * margin) / k
    th_ = (size * 0.9 + 2 * margin) / k
    xl, yl = axs.get_xlim(), axs.get_ylim()
    gx, gy = X[0], Y[:, 0]
    px = xl[0] + prefer[0] * (xl[1] - xl[0])
    py = yl[0] + prefer[1] * (yl[1] - yl[0])
    best, bd = None, np.inf
    for cx in np.linspace(xl[0] + tw / 2 + 1.0 / k, xl[1] - tw / 2 - 1.0 / k, 60):
        for cy in np.linspace(yl[0] + th_ / 2 + 1.0 / k, yl[1] - th_ / 2 - 1.0 / k, 40):
            ix = (gx >= cx - tw / 2) & (gx <= cx + tw / 2)
            iy = (gy >= cy - th_ / 2) & (gy <= cy + th_ / 2)
            sub = good[np.ix_(iy, ix)]
            if sub.size == 0 or not sub.all():
                continue
            dd = (cx - px) ** 2 + (cy - py) ** 2
            if dd < bd:
                best, bd = (cx, cy), dd
    return best


def draw_legend(F, y):
    items = [
        ('split', KIND['cond']['main'], NEG_INK, 'edge weights, Laplacian'),
        ('sq', KIND['green']['main'], None, 'pseudoinverse, resistances'),
        ('sq', KIND['grad']['main'], None, 'gradient'),
        ('sq', KIND['adam']['main'], None, 'Adam state'),
        ('sq', KIND['trust']['main'], None, 'trust region'),
        ('sq', SLATE, None, 'negative entry'),
        ('arrow', KA, None, 'VariogramAdam step'),
        ('xline', ADAM, FAIL, r'Adam step, left $\mathcal{K}$'),
    ]
    sw, gap_in, gap_out, aw = 6.2, 2.4, 5.4, 11.0
    widths = []
    for kind, c1, c2, lab in items:
        icon = aw if kind in ('arrow', 'xline') else sw
        widths.append(icon + gap_in + F.width(lab, FS_LEG))
    total = sum(widths) + gap_out * (len(items) - 1)
    print('  legend width %.1f pt (page %.1f pt)' % (total, W_PT))
    assert total < W_PT - 8.0, 'legend too wide'
    x = (W_PT - total) / 2
    for (kind, c1, c2, lab), wd in zip(items, widths):
        if kind == 'split':
            F.ax.add_patch(Polygon([(x, y - sw / 2), (x + sw, y - sw / 2), (x, y + sw / 2)], fc=c1, ec='none', zorder=5))
            F.ax.add_patch(Polygon([(x + sw, y - sw / 2), (x + sw, y + sw / 2), (x, y + sw / 2)], fc=c2, ec='none', zorder=5))
            icon = sw
        elif kind == 'sq':
            F.ax.add_patch(FancyBboxPatch((x, y - sw / 2), sw, sw, boxstyle='round,pad=0,rounding_size=1.2',
                                          fc=mix('white', c1, 0.75), ec=c1, lw=0.6, zorder=5))
            icon = sw
        elif kind == 'arrow':
            F.arrow([(x, y), (x + aw, y)], c1, lw=1.2, head=(3.4, 3.0))
            icon = aw
        else:
            F.ax.plot([x, x + aw - 2.6], [y, y], color=c1, lw=1.15, solid_capstyle='butt', zorder=5)
            F.ax.plot(x + aw - 2.6, y, marker='x', color=c2, ms=4.0, mew=1.2, zorder=5.1)
            icon = aw
        F.text(x + icon + gap_in, y, lab, FS_LEG, ha='left', va='center_baseline')
        x += wd + gap_out


# =====================================================================================================
# 4. Overlap checks (text vs text, text vs strokes and tiles)
# =====================================================================================================
def overlap_report(F, scratch, dpi=300, tol_pt=0.6):
    from PIL import Image
    fig = F.fig
    fig.set_dpi(dpi)
    renderer = fig.canvas.get_renderer()
    texts = [t for t in F.texts if t.get_text()]
    boxes = [t.get_window_extent(renderer) for t in texts]
    issues = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                issues.append('TEXT/TEXT: %r <-> %r' % (texts[i].get_text(), texts[j].get_text()))
    # render artwork without text and without background fills
    vis = {}
    for t in texts:
        vis[t] = t.get_visible()
        t.set_visible(False)
    saved = []
    for p in F.bg:
        saved.append((p, p.get_facecolor()))
        p.set_facecolor('none')
    for coll in F.bg_coll:
        saved.append((coll, coll.get_facecolor()))
        coll.set_facecolor('none')
    fig.canvas.draw()
    art = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for p, fc in saved:
        p.set_facecolor(fc)
    for t in texts:
        t.set_visible(vis[t])
    art_mask = (np.abs(art - 255).sum(-1) > 60)
    # text-only render
    hidden = []
    for a in list(F.ax.get_children()) + list(F.slice['ax'].get_children()):
        if a in texts or not hasattr(a, 'set_visible') or a is F.ax.patch or a is F.slice['ax'].patch:
            continue
        if a.__class__.__name__ in ('Spine', 'XAxis', 'YAxis'):
            continue
        hidden.append((a, a.get_visible()))
        a.set_visible(False)
    fig.canvas.draw()
    txt = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for a, v in hidden:
        a.set_visible(v)
    txt_mask = (np.abs(txt - 255).sum(-1) > 60)
    # dilate the text mask by tol_pt
    r = max(1, int(round(tol_pt * dpi / 72)))
    from scipy.ndimage import binary_dilation
    tdil = binary_dilation(txt_mask, iterations=r)
    Hpx = art_mask.shape[0]
    for t, bb in zip(texts, boxes):
        x0, x1 = int(max(bb.x0, 0)), int(min(bb.x1, art_mask.shape[1]))
        y0, y1 = int(max(Hpx - bb.y1, 0)), int(min(Hpx - bb.y0, Hpx))
        if x1 <= x0 or y1 <= y0:
            continue
        hit = (tdil[y0:y1, x0:x1] & art_mask[y0:y1, x0:x1]).sum()
        if hit > 0:
            issues.append('TEXT/ART (%d px): %r at (%.0f, %.0f) pt' % (hit, t.get_text(), bb.x0 * 72 / dpi,
                                                                     bb.y0 * 72 / dpi))
    if scratch:
        os.makedirs(scratch, exist_ok=True)
        ov = np.full(art.shape, 255, np.uint8)
        ov[art_mask] = (170, 170, 170)
        ov[txt_mask] = (0, 0, 0)
        ov[tdil & art_mask] = (255, 0, 0)
        Image.fromarray(ov).save(os.path.join(scratch, 'overlap_map.png'))
        with open(os.path.join(scratch, 'overlap_report.txt'), 'w') as fh:
            fh.write('\n'.join(issues) if issues else 'no overlaps\n')
    small = [t.get_text() for t in texts if t.get_fontsize() < FS_MIN - 1e-9]
    print('  text objects: %d, smallest font %.2f pt%s' % (len(texts), min(t.get_fontsize() for t in texts),
                                                           (' (below %.1f: %s)' % (FS_MIN, small)) if small else ''))
    assert not small, 'type below %.1f pt' % FS_MIN
    print('  overlap issues: %d' % len(issues))
    for s in issues:
        print('   - ' + s)
    fig.set_dpi(72)
    return issues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='run the pixel overlap check')
    ap.add_argument('--scratch', default=None, help='directory for the overlap map and report')
    ap.add_argument('--no-repo', action='store_true', help='skip the cross-check against src/variogramadam')
    ap.add_argument('--out', default=OUT_PDF)
    args = ap.parse_args()
    D = compute()
    print('numbers:')
    check_numbers(D)
    ops = None if args.no_repo else cross_check_repo(D)
    out_png = os.path.splitext(args.out)[0] + '.png'
    F = build(D, args.out, out_png, scratch=args.scratch, check=args.check)
    cross_check_slice(ops, F, D)
    print('wrote', args.out, 'and', out_png)


if __name__ == '__main__':
    main()
