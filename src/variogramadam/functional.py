"""Electrical quantities of a graph with signed conductances, as functions of (GraphOps, w).

    laplacian(ops, w)               L(w) = B^T diag(w) B                          (differentiable in w)
    in_cone(ops, w)                 True iff L(w) > 0 on the complement of the component indicators
    effective_resistance(ops, w)    R_e = b_e^T L(w)^+ b_e                        (the gradient of phi is -R)
    transfer_currents(ops, w)       Pi = B L(w)^+ B^T                             (m x m)
    kirchhoff_metric(ops, w)        H = Pi o Pi                                   (the Hessian of phi)
    kirchhoff_potential(ops, w)     phi(w) = -log det(L(w) + P)                   (differentiable; +inf outside K)
    kirchhoff_norm(ops, w, x)       ||x||_w = sqrt(x^T H x) = sqrt(tr((L(w)^+ L(x))^2))
    spectral_range(ops, w0, w1)     extreme eigenvalues of L(w0)^+ L(w1) on the complement of the indicators
    edge_energies(ops, X)           e_e = mean_s (X[s, i] - X[s, j])^2 for samples X (N x n), e = (i, j)
    gff_nll(ops, w, e)              negative log-likelihood per sample of the Gaussian free field with precision L(w)

The spanning-forest polynomial is T_G(w) = det(L(w) + P) / prod_k n_k (n_k: sizes of the components), so phi differs
from the barrier -log T_G only by a constant. If ||x||_w <= r < 1, then w + x lies in the cone and
(1 - r) L(w) <= L(w + x) <= (1 + r) L(w).
"""
import math

import torch

from .graphops import GraphOps, OutsideCone


def laplacian(ops: GraphOps, w):
    """Weighted Laplacian L(w) (n x n, dense), differentiable in w."""
    return ops.laplacian(w)


def in_cone(ops: GraphOps, w):
    """True if w lies in the Kirchhoff cone (Cholesky test of L(w) + P)."""
    return ops.in_cone(w)


def effective_resistance(ops: GraphOps, w):
    """Effective resistances R_e = b_e^T L(w)^+ b_e of all edges; raises OutsideCone outside the cone."""
    return ops.resistances(w)


def transfer_currents(ops: GraphOps, w):
    """Transfer-current matrix Pi(w) = B L(w)^+ B^T (m x m); its diagonal holds the effective resistances."""
    return ops.transfer(w)


def kirchhoff_metric(ops: GraphOps, w):
    """Kirchhoff metric H(w) = Pi(w) o Pi(w): the Hessian of the Kirchhoff potential and twice the Fisher information
    of one observation of the Gaussian free field with precision L(w)."""
    Pi = ops.transfer(w)
    return Pi * Pi


def kirchhoff_potential(ops: GraphOps, w):
    """phi(w) = -log det(L(w) + P), the log-barrier of the Kirchhoff cone (+inf outside it). Differentiable in w, with
    gradient -R(w) and Hessian Pi(w) o Pi(w)."""
    C, info = torch.linalg.cholesky_ex(ops.laplacian(w) + ops.P.to(w.dtype))
    if int(info) != 0:
        return torch.tensor(float('inf'), dtype=w.dtype, device=w.device)
    return -2 * torch.log(torch.diagonal(C)).sum()


def kirchhoff_norm(ops: GraphOps, w, x):
    """Local norm ||x||_w = sqrt(tr((L(w)^+ L(x))^2)) = sqrt(x^T H(w) x) of a step x at w, computed with one dense
    n x n product and without the m x m metric."""
    M = ops.green(w)
    X = M @ ops.laplacian(x.detach().to(M.dtype))
    return torch.sqrt(torch.clamp((X * X.T).sum(), min=0))


def _complement_basis(ops: GraphOps):
    """Orthonormal basis (n x (n - c)) of the complement of the component indicators."""
    ev, V = torch.linalg.eigh(ops.P)
    return V[:, ev < 0.5]


def spectral_range(ops: GraphOps, w0, w1):
    """(lambda_min, lambda_max) of L(w0)^+ L(w1) restricted to the complement U-perp of the component indicators,
    i.e. the best constants with lambda_min L(w0) <= L(w1) <= lambda_max L(w0). VariogramAdam keeps both in
    [1 - rho, 1 + rho] for consecutive iterates."""
    Q = _complement_basis(ops)
    A0 = Q.T @ ops.laplacian(w0.detach().to(ops.dtype)) @ Q
    A1 = Q.T @ ops.laplacian(w1.detach().to(ops.dtype)) @ Q
    C, info = torch.linalg.cholesky_ex(A0)
    if int(info) != 0:
        raise OutsideCone('w0 is not in the Kirchhoff cone')
    X = torch.linalg.solve_triangular(C, A1, upper=False)
    X = torch.linalg.solve_triangular(C, X.T, upper=False)
    ev = torch.linalg.eigvalsh(0.5 * (X + X.T))
    return float(ev[0]), float(ev[-1])


def edge_energies(ops: GraphOps, X):
    """Empirical edge energies e_e = mean over samples of (x_i - x_j)^2 for the samples X (N x n)."""
    X = torch.as_tensor(X, dtype=ops.dtype, device=ops.device)
    return ((X[:, ops.src] - X[:, ops.dst]) ** 2).mean(0)


def gff_nll(ops: GraphOps, w, energies):
    """Negative log-likelihood per sample (nats) of the Gaussian free field with precision L(w) on the complement of
    the component indicators, for samples with edge energies `energies`:

        0.5 * ( <w, e> - log det(L(w) + P) + (n - c) log(2 pi) ).

    It is convex in w, and its minimizer w_hat satisfies R(w_hat) = e (maximum likelihood matches the effective
    resistance of every edge to its energy). +inf outside the cone."""
    const = 0.5 * (ops.n - ops.ncomp) * math.log(2 * math.pi)
    return 0.5 * ((w * energies).sum() + kirchhoff_potential(ops, w)) + const
