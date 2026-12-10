"""Checks of the package on small graphs (CPU, a few seconds): membership in the Kirchhoff cone for signed weights,
the derivatives of the barrier phi, the Kirchhoff norm and the spectral guarantee of the trust region, feasibility of
VariogramAdam for every step size, the reduction to Adam on log-weights on trees, the maximum-likelihood fixed point
of the Gaussian free field, and the minimizer of the teacher objective."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(REPO, 'src'))
import variogramadam as ka  # noqa: E402
from variogramadam import (GraphOps, VariogramAdam, VariogramAdamN, effective_resistance, edge_energies,  # noqa: E402
                           gff_nll, in_cone, kirchhoff_metric, kirchhoff_norm, kirchhoff_potential, laplacian,
                           make_edge_optimizer, pixel_graph, spectral_range, transfer_currents)

torch.set_default_dtype(torch.float64)


# ------------------------------------------------------------------------------------------------------------ helpers
def random_graph(rng, sizes=(7, 5, 4), p=0.5):
    """A graph with one connected component per entry of sizes: a random spanning tree of each node set plus every
    other pair of its nodes with probability p."""
    edges, off = set(), 0
    for k in sizes:
        nodes = off + rng.permutation(k)
        for i in range(1, k):
            j = nodes[rng.integers(0, i)]
            edges.add((min(nodes[i], j), max(nodes[i], j)))
        for i in range(k):
            for j in range(i + 1, k):
                if rng.random() < p:
                    edges.add((off + i, off + j))
        off += k
    e = np.array(sorted(edges))
    return GraphOps(e[:, 0], e[:, 1], off)


def random_tree(rng, n):
    e = [(int(rng.integers(0, i)), i) for i in range(1, n)]
    e = np.array(e)
    return GraphOps(e[:, 0], e[:, 1], n)


def complement_basis(ops):
    """orthonormal basis of the complement U-perp of the component indicators"""
    ev, V = torch.linalg.eigh(ops.P)
    return V[:, ev < 0.5]


def min_eig_perp(ops, w):
    Q = complement_basis(ops)
    return float(torch.linalg.eigvalsh(Q.T @ laplacian(ops, w) @ Q)[0])


def signed_point(ops, rng, push=3.0, frac=0.9):
    """A point of the Kirchhoff cone with negative entries: from positive weights w0, move along a random signed
    direction to frac times the distance to the boundary of the cone."""
    w0 = torch.tensor(np.exp(rng.normal(size=ops.m)))
    z = torch.tensor(rng.normal(size=ops.m)) * w0 * push
    lo, hi = 0.0, 1.0
    if in_cone(ops, w0 + z):
        return w0 + z
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if in_cone(ops, w0 + mid * z) else (lo, mid)
    return w0 + frac * lo * z


def pinv_laplacian(ops, w):
    return torch.linalg.pinv(laplacian(ops, w), hermitian=True)


# --------------------------------------------------------------------------------------------------- Kirchhoff cone
def test_cone_membership_signed_examples():
    # triangle with weights a, b > 0: the third edge may be negative down to -ab/(a+b) (the two others in series)
    tri = GraphOps([0, 1, 2], [1, 2, 0], 3)
    a, b = 1.0, 2.0
    limit = -a * b / (a + b)
    assert in_cone(tri, torch.tensor([a, b, limit * 0.999]))
    assert not in_cone(tri, torch.tensor([a, b, limit * 1.001]))
    # a negative bridge is never admissible; a negative edge on a cycle is admissible iff |w_e| < 1 / R_e(G - e)
    rng = np.random.default_rng(0)
    ops = random_graph(rng, sizes=(8,), p=0.5)
    w = torch.tensor(np.exp(rng.normal(size=ops.m)))
    for e in range(ops.m):
        we = w.clone()
        we[e] = 0.0
        if not in_cone(ops, we):                      # e is a bridge
            we[e] = -1e-9
            assert not in_cone(ops, we)
            continue
        limit = 1.0 / float(effective_resistance(ops, we)[e])
        we[e] = -(1 - 1e-6) * limit
        assert in_cone(ops, we)
        we[e] = -(1 + 1e-6) * limit
        assert not in_cone(ops, we)
    # several components: the Cholesky test agrees with the smallest eigenvalue of L(w) on U-perp
    ops = random_graph(rng, sizes=(6, 5, 3, 2))
    assert ops.ncomp == 4
    agree = {True: 0, False: 0}
    for _ in range(200):
        w = torch.tensor(np.exp(rng.normal(size=ops.m))) + torch.tensor(rng.normal(size=ops.m)) * 1.5
        lam = min_eig_perp(ops, w)
        if abs(lam) > 1e-9:
            assert in_cone(ops, w) == (lam > 0)
            agree[lam > 0] += 1
    assert agree[True] > 10 and agree[False] > 10
    assert in_cone(ops, torch.ones(ops.m))            # every positive weight vector lies in the cone


# --------------------------------------------------------------------------------- derivatives of the barrier phi
def test_potential_gradient_is_minus_resistance_and_hessian_is_pi_hadamard_pi():
    rng = np.random.default_rng(1)
    ops = random_graph(rng, sizes=(6, 5, 3))
    w = signed_point(ops, rng)
    assert (w < 0).any() and in_cone(ops, w)
    R = effective_resistance(ops, w)
    Pi = transfer_currents(ops, w)
    H = kirchhoff_metric(ops, w)
    # resistances and transfer currents from the pseudoinverse
    B = torch.zeros(ops.m, ops.n)
    B[torch.arange(ops.m), ops.src] = 1.0
    B[torch.arange(ops.m), ops.dst] = -1.0
    Lp = pinv_laplacian(ops, w)
    assert torch.allclose(Pi, B @ Lp @ B.T, atol=1e-10)
    assert torch.allclose(R, torch.diagonal(Pi), atol=1e-12)
    assert torch.allclose(H, Pi * Pi)
    # gradient: autograd and central differences
    wv = w.clone().requires_grad_(True)
    g, = torch.autograd.grad(kirchhoff_potential(ops, wv), wv)
    assert torch.allclose(g, -R, rtol=1e-9, atol=1e-12)
    h = 1e-6
    fd = torch.zeros(ops.m)
    for e in range(ops.m):
        d = torch.zeros(ops.m)
        d[e] = h
        fd[e] = (kirchhoff_potential(ops, w + d) - kirchhoff_potential(ops, w - d)) / (2 * h)
    assert torch.allclose(fd, -R, rtol=1e-6, atol=1e-8)
    # Hessian: central differences of the gradient -R, and autograd
    fdH = torch.zeros(ops.m, ops.m)
    for f in range(ops.m):
        d = torch.zeros(ops.m)
        d[f] = h
        fdH[:, f] = -(effective_resistance(ops, w + d) - effective_resistance(ops, w - d)) / (2 * h)
    assert torch.allclose(fdH, H, rtol=1e-5, atol=1e-7)
    Ha = torch.autograd.functional.hessian(lambda v: kirchhoff_potential(ops, v), w)
    assert torch.allclose(Ha, H, rtol=1e-8, atol=1e-10)
    # Foster's theorem (logarithmic homogeneity of phi): sum_e w_e R_e = n - c
    assert abs(float((w * R).sum()) - (ops.n - ops.ncomp)) < 1e-9


def test_forest_metric_is_log_weight_metric():
    rng = np.random.default_rng(2)
    ops = random_tree(rng, 12)
    w = torch.tensor(np.exp(rng.normal(size=ops.m)))
    assert torch.allclose(effective_resistance(ops, w), 1.0 / w)
    assert torch.allclose(transfer_currents(ops, w), torch.diag(1.0 / w), atol=1e-12)


# ----------------------------------------------------------------------- Kirchhoff norm and spectral trust region
def test_kirchhoff_norm_identity():
    rng = np.random.default_rng(3)
    ops = random_graph(rng, sizes=(7, 4, 3))
    for _ in range(5):
        w = signed_point(ops, rng)
        x = torch.tensor(rng.normal(size=ops.m))
        H = kirchhoff_metric(ops, w)
        Lp = pinv_laplacian(ops, w)
        T = Lp @ laplacian(ops, x)
        quad = float(x @ H @ x)
        assert abs(quad - float(torch.trace(T @ T))) < 1e-8 * quad
        assert abs(quad - float(kirchhoff_norm(ops, w, x)) ** 2) < 1e-8 * quad


def test_dikin_ball_is_spectral():
    """If ||x||_w <= r < 1, then w + x is in the cone and (1 - r) L(w) <= L(w + x) <= (1 + r) L(w)."""
    rng = np.random.default_rng(4)
    ops = random_graph(rng, sizes=(6, 6, 3))
    for r in (0.1, 0.5, 0.9, 0.99):
        for _ in range(10):
            w = signed_point(ops, rng)
            x = torch.tensor(rng.normal(size=ops.m)) * w.abs()
            x = x * (r / float(kirchhoff_norm(ops, w, x)))
            assert in_cone(ops, w + x)
            lo, hi = spectral_range(ops, w, w + x)
            assert 1 - r - 1e-9 <= lo and hi <= 1 + r + 1e-9


@pytest.mark.parametrize('rho', [0.25, 0.5, 0.9])
def test_trust_region_guarantee_of_a_step(rho):
    """After every step, the eigenvalues of L(w_t)^+ L(w_{t+1}) on U-perp lie in [1 - rho, 1 + rho].

    The bound is exact; the tolerance 1e-6 covers the rounding error of recomputing the local norm and the
    spectrum in double precision, which grows with the condition number of L(w_t) near the boundary.
    """
    rng = np.random.default_rng(5)
    for trial in range(4):
        ops = random_graph(rng, sizes=(7, 5, 4))
        w = signed_point(ops, rng).requires_grad_(False)
        for lr in (0.3, 10.0, 100.0):
            wv = w.clone()
            opt = VariogramAdam(ops, wv, lr=lr, rho=rho)
            capped = 0
            for t in range(15):
                w0 = wv.clone()
                info = opt.step(torch.tensor(rng.normal(size=ops.m)) * 10.0 ** rng.uniform(-3, 3))
                x = wv - w0
                assert float(kirchhoff_norm(ops, w0, x)) <= rho * (1 + 1e-6)
                lo, hi = spectral_range(ops, w0, wv)
                assert 1 - rho - 1e-6 <= lo and hi <= 1 + rho + 1e-6
                capped += info['r'] >= rho * (1 - 1e-12)
            assert opt.backtracks == 0                    # the numerical safeguard never triggers
            if lr >= 10:
                assert capped > 0                         # the cap was active


# -------------------------------------------------------------------------------- feasibility for every step size
def test_variogramadam_stays_in_the_cone_for_large_step_sizes():
    rng = np.random.default_rng(6)
    ops = random_graph(rng, sizes=(8, 6))
    w_init = signed_point(ops, rng, frac=0.95)
    for lr in (0.1, 1.0, 10.0, 100.0):
        w = w_init.clone()
        opt = VariogramAdam(ops, w, lr=lr)
        for t in range(60):
            # adversarial gradient: lower every weight (toward the boundary of the cone), plus noise
            g = torch.ones(ops.m) + 0.5 * torch.tensor(rng.normal(size=ops.m))
            opt.step(g)
            assert in_cone(ops, w)
        assert opt.backtracks == 0
        assert min_eig_perp(ops, w) > 0
    # Adam on the raw weights leaves the cone on the same problem
    w = torch.nn.Parameter(w_init.clone())
    opt = make_edge_optimizer('adam', ops, w, 1.0)
    left = False
    for t in range(60):
        opt.step(torch.ones(ops.m))
        if not in_cone(ops, w.detach()):
            left = True
            break
    assert left


# ---------------------------------------------------------------------------------------------- forests: log-Adam
def test_forest_reduction_to_adam_on_log_weights():
    """On a tree R_e = 1/w_e: VariogramAdam is Adam on the log-weight gradient w * g with the update w (1 + c u), and
    one step agrees with Adam on log-weights (update w exp(u)) to first order in the step size."""
    rng = np.random.default_rng(7)
    ops = random_tree(rng, 15)
    w_star = torch.tensor(np.exp(rng.normal(size=ops.m) * 2))
    R_star = effective_resistance(ops, w_star)

    def grad(w):
        wv = w.clone().requires_grad_(True)
        f = (wv * R_star).sum() + kirchhoff_potential(ops, wv)
        return torch.autograd.grad(f, wv)[0]

    # exact reduction over many steps (reference: Adam written out for the log-weight gradient)
    lr, rho, b1, b2, eps = 0.3, 0.5, 0.9, 0.999, 1e-16
    w = torch.ones(ops.m)
    opt = VariogramAdam(ops, w, lr=lr, rho=rho)
    v_ref = torch.ones(ops.m)
    m_ref, s_ref = torch.zeros(ops.m), torch.zeros(ops.m)
    for t in range(1, 41):
        g_ref = grad(v_ref) * v_ref                       # gradient with respect to log w
        m_ref = b1 * m_ref + (1 - b1) * g_ref
        s_ref = b2 * s_ref + (1 - b2) * g_ref * g_ref
        u = -lr * (m_ref / (1 - b1 ** t)) / ((s_ref / (1 - b2 ** t)).sqrt() + eps)
        c = min(1.0, rho / float(u.norm()))               # on a tree ||x||_w = ||x / w||_2 = ||u||_2
        v_ref = v_ref * (1 + c * u)
        opt.step(grad(w))
        assert torch.allclose(w, v_ref, rtol=1e-10, atol=0)
    # first order: one step of VariogramAdam against one step of Adam on log-weights (same epsilon)
    for lr in (1e-2, 1e-3):
        w0 = torch.tensor(np.exp(rng.normal(size=ops.m)))
        g = grad(w0)
        wk, wl = w0.clone(), torch.nn.Parameter(w0.clone())
        VariogramAdam(ops, wk, lr=lr).step(g)
        make_edge_optimizer('logadam_e16', ops, wl, lr).step(g)
        dk, dl = torch.log(wk / w0), torch.log(wl.detach() / w0)
        assert torch.allclose(dl, -lr * torch.sign(g * w0), rtol=1e-12)
        assert float((dk - dl).abs().max()) <= 0.51 * lr ** 2          # log(1 + u) - u = -u^2 / 2 + O(u^3)


# ------------------------------------------------------------------------------------------- Gaussian free fields
def test_gff_maximum_likelihood_matches_resistances_to_edge_energies():
    """The maximizer of the likelihood of a Laplacian Gaussian graphical model satisfies R(w_hat) = e_hat."""
    rng = np.random.default_rng(8)
    n, src, dst = pixel_graph(4, math.sqrt(2))      # 4 x 4 pixels, neighbours and diagonals: 16 nodes, 42 edges
    ops = GraphOps(src, dst, n)
    diag = torch.tensor([abs(int(i) // 4 - int(j) // 4) == 1 and abs(int(i) % 4 - int(j) % 4) == 1
                         for i, j in zip(src, dst)])
    w_star = torch.where(diag, torch.tensor(-0.15), torch.tensor(1.0))   # repulsive diagonals
    assert in_cone(ops, w_star)
    # samples of the field with precision L(w_star) on U-perp
    Lp = pinv_laplacian(ops, w_star)
    ev, U = torch.linalg.eigh(Lp)
    X = (U * ev.clamp_min(0).sqrt()) @ torch.tensor(rng.normal(size=(n, 4000)))
    e_hat = edge_energies(ops, X.T)
    # Fisher scoring with the trust region: VariogramAdam-N with step size 2 on the NLL per sample
    w = torch.full((ops.m,), (n - 1) / float(e_hat.sum()))
    opt = VariogramAdamN(ops, w, lr=2.0)
    for t in range(80):
        wv = w.clone().requires_grad_(True)
        g, = torch.autograd.grad(gff_nll(ops, wv, e_hat), wv)
        opt.step(g)
    R = effective_resistance(ops, w)
    assert float((R / e_hat - 1).abs().max()) < 1e-9
    assert (w[diag] < 0).all()                      # the fit recovers the repulsive couplings
    assert float((w - w_star).abs().max()) < 0.15
    # the gradient of the NLL is (e_hat - R) / 2
    wv = w.clone().requires_grad_(True)
    g, = torch.autograd.grad(gff_nll(ops, wv, e_hat), wv)
    assert torch.allclose(g, 0.5 * (e_hat - R), atol=1e-12)
    # VariogramAdam approaches the same fixed point
    v = torch.full((ops.m,), (n - 1) / float(e_hat.sum()))
    opt = VariogramAdam(ops, v, lr=0.1)
    for t in range(1500):
        opt.lr = 0.1 * 0.5 * (1 + math.cos(math.pi * t / 1500))
        vv = v.clone().requires_grad_(True)
        g, = torch.autograd.grad(gff_nll(ops, vv, e_hat), vv)
        opt.step(g)
    assert float((effective_resistance(ops, v) / e_hat - 1).abs().max()) < 1e-3


def teacher_objective(ops, R_star):
    """f(w) = (<w, R(w_star)> + phi(w)) / n: 2/n times the KL divergence from the teacher's field, up to a constant"""
    return lambda w: ((w * R_star).sum() + kirchhoff_potential(ops, w)) / ops.n


def test_teacher_objective_is_stationary_at_the_teacher():
    rng = np.random.default_rng(9)
    ops = random_graph(rng, sizes=(9, 6))
    w_star = signed_point(ops, rng)
    f = teacher_objective(ops, effective_resistance(ops, w_star))
    wv = w_star.clone().requires_grad_(True)
    g, = torch.autograd.grad(f(wv), wv)
    assert float(g.abs().max()) < 1e-12
    f0 = float(f(w_star))
    for _ in range(20):                                 # strictly convex: every nearby point is worse
        x = torch.tensor(rng.normal(size=ops.m))
        x = x * (0.3 / float(kirchhoff_norm(ops, w_star, x)))
        assert float(f(w_star + x)) > f0


def test_teacher_problem_of_the_experiments():
    """The signed teacher of run_teacher.py on the karate club: negative edges, in the cone, stationary point."""
    pytest.importorskip('networkx')
    sys.path.insert(0, os.path.join(REPO, 'experiments'))
    from teacher_problems import problem
    n, src, dst, ops, w_star = problem('karate', 'sgm4')
    assert (n, ops.m) == (34, 78) and int((w_star < 0).sum()) > 0 and in_cone(ops, w_star)
    f = teacher_objective(ops, effective_resistance(ops, w_star))
    wv = w_star.clone().requires_grad_(True)
    g, = torch.autograd.grad(f(wv), wv)
    assert float(g.abs().max()) < 1e-12
    # VariogramAdam from equal weights (the protocol of the paper) descends toward the teacher
    w = torch.full((ops.m,), float(w_star.abs().mean()))
    opt = VariogramAdam(ops, w, lr=0.3)
    gaps = []
    for t in range(300):
        opt.lr = 0.3 * 0.5 * (1 + math.cos(math.pi * t / 300))
        wv = w.clone().requires_grad_(True)
        loss = f(wv)
        g, = torch.autograd.grad(loss, wv)
        gaps.append(float(loss) - float(f(w_star)))
        opt.step(g)
    assert gaps[-1] < 1e-3 * gaps[0]


# ----------------------------------------------------------------------------------------------------- the factory
def test_every_method_of_the_paper_takes_a_step():
    rng = np.random.default_rng(10)
    ops = random_graph(rng, sizes=(6, 5))
    w_star = signed_point(ops, rng)
    f = teacher_objective(ops, effective_resistance(ops, w_star))
    names = ['kadam_d', 'ours_ng3', 'ours_ng3n', 'ours_e', 'kadam_rho0.25', 'kadam_rho0.9', 'kadam_rho1e9', 'adam',
             'adam_bt', 'adam_clamp', 'logadam', 'adam_e16', 'adam_bt_e16', 'adam_clamp_e16', 'logadam_e16',
             'adam_bt_tr', 'logadam_tr', 'lbfgs_bt', 'newton_bt']
    for name in names:
        w = torch.nn.Parameter(torch.ones(ops.m))
        opt = make_edge_optimizer(name, ops, w, 1.0 / ops.n if name == 'newton_bt' else 0.1)
        if hasattr(opt, 'loss_fn'):
            opt.loss_fn = lambda v: float(f(v))
        f0 = float(f(w.detach()))
        for _ in range(3):
            g, = torch.autograd.grad(f(w), w)
            opt.step(g)
        assert in_cone(ops, w.detach()) and float(f(w.detach())) < f0, name
    assert isinstance(make_edge_optimizer('kadam_d', ops, torch.ones(ops.m), 0.1), VariogramAdam)
    assert isinstance(make_edge_optimizer('ours_ng3', ops, torch.ones(ops.m), 2.0), VariogramAdamN)
    with pytest.raises(ValueError):
        make_edge_optimizer('sgd', ops, torch.ones(ops.m), 0.1)
    assert ka.make is make_edge_optimizer


def test_run_teacher_script(tmp_path):
    """Smoke test of the experiment script: five epochs of VariogramAdam on the signed karate-club teacher."""
    pytest.importorskip('networkx')
    out = tmp_path / 'karate.json'
    env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONPATH=os.path.join(REPO, 'src'))
    subprocess.run([sys.executable, os.path.join(REPO, 'experiments', 'run_teacher.py'), '--graph', 'karate',
                    '--teacher', 'sgm4', '--task', 'kl', '--method', 'kadam_d', '--lr', '0.3', '--epochs', '5',
                    '--sched', 'cos', '--out', str(out)], check=True, env=env, capture_output=True)
    rec = json.load(open(out))
    assert rec['done'] and not rec['diverged'] and rec['status'] == 'ok'
    assert [q['epoch'] for q in rec['curve']] == [1, 2, 3, 4, 5]
    assert rec['curve'][-1]['train'] < rec['initial_train'] and rec['teacher_info']['neg'] > 0
