"""Laplacian operations for a fixed undirected simple graph with signed edge weights (conductances).

A graph G with n nodes, m edges and c connected components has the incidence vectors b_e = 1_i - 1_j of its edges
e = (i, j). A conductance vector w in R^m defines the weighted Laplacian

    L(w) = sum_e w_e b_e b_e^T = B^T diag(w) B,

which vanishes on the span U of the component indicators. The Kirchhoff cone of G is

    K_G = {w : L(w) is positive definite on the orthogonal complement of U}.

It is an open convex cone that contains every positive weight vector and many signed ones. For w in K_G the class
GraphOps evaluates

    M(w)  = (L(w) + P)^{-1} = L(w)^+ + P    P: orthogonal projector onto U
    Pi(w) = B M(w) B^T                       transfer currents (m x m), Pi_ef = b_e^T L(w)^+ b_f
    R_e   = Pi_ee                            effective resistance of edge e
    H(w)  = Pi(w) o Pi(w)                    Kirchhoff metric, the Hessian of phi(w) = -log det(L(w) + P)

Membership in K_G is decided by a Cholesky factorization of L(w) + P. Every operation is dense, so a step costs
O(n^3) operations and O(n^2) memory (O(m^2) for the transfer currents).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import torch


class OutsideCone(RuntimeError):
    """Raised when the Green's function is requested at weights outside the Kirchhoff cone."""


class GraphOps:
    """Dense Laplacian, Green's function, effective resistances and transfer currents of a fixed graph.

    Args:
        src, dst: endpoints of the m edges (integer sequences of equal length, no self-loops, every edge listed once).
        n: number of nodes.
        device: device of the Green's function and of the optimizer states.
        dtype: precision of the Green's function (float64 by default; every experiment of the paper uses it).

    Attributes:
        n, m: numbers of nodes and edges; ncomp: number of connected components.
        P: orthogonal projector onto the span of the component indicators (n x n).
        src, dst: edge endpoints (long tensors); deg: unweighted node degrees.
    """

    def __init__(self, src, dst, n, device='cpu', dtype=torch.float64):
        src = torch.as_tensor(np.asarray(src), dtype=torch.long)
        dst = torch.as_tensor(np.asarray(dst), dtype=torch.long)
        assert src.numel() == dst.numel() and bool((src != dst).all())
        self.n, self.m = int(n), int(src.numel())
        self.device, self.dtype = torch.device(device), dtype
        A = sp.coo_matrix((np.ones(self.m), (src.numpy(), dst.numpy())), shape=(self.n, self.n))
        self.ncomp, lab = connected_components(A, directed=False)
        lab = torch.as_tensor(lab, dtype=torch.long)
        sizes = torch.bincount(lab, minlength=self.ncomp).to(dtype)
        self.P = ((lab[:, None] == lab[None, :]).to(dtype) / sizes[lab][:, None]).to(self.device)
        self.src, self.dst = src.to(self.device), dst.to(self.device)
        n = self.n
        self._idx = torch.cat([self.src * n + self.dst, self.dst * n + self.src,
                               self.src * n + self.src, self.dst * n + self.dst])
        self.deg = torch.bincount(torch.cat([src, dst]), minlength=n).to(dtype).to(self.device)

    # ----- Laplacian (differentiable in w)
    def laplacian(self, w):
        """Dense weighted Laplacian L(w) = B^T diag(w) B (n x n), differentiable in w."""
        n = self.n
        val = torch.cat([-w, -w, w, w])
        return torch.zeros(n * n, dtype=w.dtype, device=w.device).index_add(0, self._idx, val).view(n, n)

    def lap_apply(self, w, X):
        """L(w) X without forming L (X: n x k)."""
        d = (X[self.src] - X[self.dst]) * w[:, None].to(X.dtype)
        out = torch.zeros_like(X)
        out.index_add_(0, self.src, d)
        out.index_add_(0, self.dst, -d)
        return out

    # ----- cone membership and Green's function
    def chol(self, w):
        """Cholesky factor of L(w) + P and the LAPACK flag info (info == 0 if and only if w lies in the cone)."""
        L = self.laplacian(w.detach().to(self.dtype)) + self.P
        C, info = torch.linalg.cholesky_ex(L)
        return C, int(info.item())

    def in_cone(self, w):
        """True if L(w) is positive definite on the complement of the component indicators (Cholesky test)."""
        return self.chol(w)[1] == 0

    def green(self, w):
        """M(w) = (L(w) + P)^{-1} = L(w)^+ + P; raises OutsideCone if w is not in the Kirchhoff cone."""
        C, info = self.chol(w)
        if info != 0:
            raise OutsideCone('weights left the Kirchhoff cone')
        return torch.cholesky_inverse(C)

    def transfer(self, w, M=None):
        """Transfer-current matrix Pi(w) = B L(w)^+ B^T (m x m); M: the Green's function at w, if already computed."""
        M = self.green(w) if M is None else M
        Y = M[self.src] - M[self.dst]
        return Y[:, self.src] - Y[:, self.dst]

    def resistances(self, w, M=None):
        """Effective resistances R_e = b_e^T L(w)^+ b_e of all edges, the diagonal of Pi(w)."""
        M = self.green(w) if M is None else M
        return M[self.src, self.src] + M[self.dst, self.dst] - 2 * M[self.src, self.dst]

    # ----- diagnostics
    def min_eig(self, w):
        """Smallest eigenvalue of L(w) on the complement of the component indicators."""
        L = self.laplacian(w.detach().to(self.dtype))
        ev = torch.linalg.eigvalsh(L + 1e6 * self.P)
        return float(ev[0])

    def spectral_ratio(self, w0, w1):
        """Thompson distance: the largest |log lambda| over the generalized eigenvalues lambda of L(w1) + P against
        L(w0) + P (inf if w0 is outside the cone or L(w1) is not positive definite on the complement of U)."""
        C, info = self.chol(w0)
        if info != 0:
            return float('inf')
        L1 = self.laplacian(w1.detach().to(self.dtype)) + self.P
        X = torch.linalg.solve_triangular(C, L1, upper=False)
        X = torch.linalg.solve_triangular(C, X.T, upper=False)
        ev = torch.linalg.eigvalsh(0.5 * (X + X.T))
        if ev[0] <= 0:
            return float('inf')
        return float(torch.log(ev).abs().max())
