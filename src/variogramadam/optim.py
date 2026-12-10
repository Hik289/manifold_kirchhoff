"""Optimizers for the signed edge weights (conductances) of a graph.

Every optimizer holds the conductance vector w (a tensor, updated in place) and the GraphOps of the graph, and exposes
``step(g)``: one update from the Euclidean gradient g = df/dw at the current w. The step size is the attribute ``lr``
(for the baselines built on torch.optim.Adam, ``opt.opt.param_groups[i]['lr']``), so a schedule can change it between
steps.

Methods of the paper, under the names used by ``make_edge_optimizer``, the experiment scripts and the result files:

    'kadam_d'         VariogramAdam (Algorithm 1): Adam in the resistance frame with the Kirchhoff trust region;
                      betas (0.9, 0.999), eps 1e-16, trust radius rho = 0.5.
    'ours_ng3'        VariogramAdam-N: natural-gradient step -lr H(w)^{-1} g with the trust radius rho = 1/3.
    'ours_ng3n'       the same optimizer; run_teacher.py sets its step to n (Fisher scoring of the teacher objective).
    'ours_ng'         the same step with the trust radius 0.5 (used only for the timings of the cost table).
    'kadam_rho<r>'    ablation: VariogramAdam with the trust radius r (r = 1e9 keeps only the cone test).
    'ours_e'          ablation: Adam's moments kept in edge units instead of the resistance frame.
    'adam'            Adam on the raw signed weights; the experiment scripts stop a run when an iterate leaves the cone.
    'adam_bt'         Adam on the raw weights, each step halved (at most 40 times) until it lands in the cone.
    'adam_clamp'      Adam on the raw weights followed by clamping at zero (projection onto w >= 0).
    'logadam'         Adam on theta = log w (positive weights only).
    '<baseline>_e16'  the four baselines above with Adam's epsilon 1e-16 instead of 1e-8.
    'adam_bt_tr', 'logadam_tr'   controls: two baselines whose steps are capped by the Kirchhoff trust region 0.5.
    'lbfgs_bt'        L-BFGS (memory 10) on the raw weights with Armijo backtracking and a Cholesky test of the cone.
    'newton_bt'       damped Newton on the raw weights with Armijo backtracking (Gaussian-free-field objectives).

Notation: R are the effective resistances, Pi the transfer currents and H = Pi o Pi the Kirchhoff metric at w
(see graphops); the local norm of a step x at w is ||x||_w = sqrt(x^T H x) = sqrt(tr((L(w)^+ L(x))^2)). A step of
local norm r < 1 satisfies (1 - r) L(w) <= L(w + x) <= (1 + r) L(w).
"""
import math

import torch

from .graphops import OutsideCone  # noqa: F401  (re-exported for the experiment scripts)


def _cholesky_jitter(G):
    """Cholesky factor of the symmetric matrix G, adding the jitter 1e-13 * mean(diag G) * 10^k with the smallest k
    that makes the factorization succeed (no jitter if G is numerically positive definite)."""
    C, info = torch.linalg.cholesky_ex(G)
    jit = 1e-13 * G.diagonal().mean()
    while int(info) != 0:
        jit = jit * 10
        C, info = torch.linalg.cholesky_ex(G + jit * torch.eye(G.shape[0], dtype=G.dtype, device=G.device))
    return C


class KAdam:
    """Adam in the resistance frame with the Kirchhoff trust region (general form; the paper's method is
    VariogramAdam below, which is KAdam with diag=True).

    With diag=True one step is

        gamma = g / R                                              frame gradient (R: effective resistances at w)
        m = b1 m + (1 - b1) gamma,  v = b2 v + (1 - b2) gamma^2    moments kept in the frame
        x = -lr * mhat / ((sqrt(vhat) + eps) * R)                  frame step taken back to edge units
        x <- x * min(1, rho / ||x||_w)                             Kirchhoff trust region
        w <- w + x

    so that (1 - rho) L(w) <= L(w + x) <= (1 + rho) L(w). The frame gradient is computed as R * (g / R^2), the frame
    coordinates of the diagonal natural gradient. On a forest R_e = 1/w_e and the frame gradient is the gradient with
    respect to log w, so VariogramAdam is Adam on log-weights to first order.

    With diag=False the frame gradient is R * H(w)^{-1} g with the full Kirchhoff metric H (factored every `refresh`
    steps); with sym=True Adam's per-edge second moments rescale the frame metric diag(1/R) H diag(1/R). Both are
    exploratory variants that the paper does not report.

    A Cholesky test of the cone halves the step if the new iterate fails it, as a numerical safeguard; for rho < 1 it
    never triggers in exact arithmetic. step(g) returns {'r': local length of the step (after the cap),
    'bt': safeguard halvings so far, 'cap': shortened steps so far}; the attributes backtracks and cap_hits hold the
    same counts.
    """

    def __init__(self, ops, w, lr, betas=(0.9, 0.999), eps=1e-16, rho=0.5, diag=False, refresh=1, sym=False):
        self.ops, self.w, self.lr = ops, w, lr
        self.b1, self.b2 = betas
        self.eps, self.rho, self.diag, self.refresh, self.sym = eps, rho, diag, refresh, sym
        self.t = 0
        self.m = torch.zeros(ops.m, dtype=ops.dtype, device=ops.device)
        self.v = torch.zeros(ops.m, dtype=ops.dtype, device=ops.device)
        self.backtracks = 0
        self.cap_hits = 0
        self._fac = None

    @torch.no_grad()
    def step(self, g):
        ops = self.ops
        w = self.w.detach().to(ops.dtype)
        g = g.detach().to(ops.dtype)
        M = ops.green(w)
        R = ops.resistances(w, M)
        if self.sym:
            # frame metric Gamma = diag(1/R) H diag(1/R) (unit diagonal), rescaled by Adam's per-edge second moments:
            # A = S^{1/2} Gamma S^{1/2}; step u = -lr A^{-1} mhat in frame units
            Pi = ops.transfer(w, M); G = Pi * Pi
            gam = g / R
            self.t += 1
            self.m.mul_(self.b1).add_(gam, alpha=1 - self.b1)
            self.v.mul_(self.b2).addcmul_(gam, gam, value=1 - self.b2)
            mh = self.m / (1 - self.b1 ** self.t)
            vh = self.v / (1 - self.b2 ** self.t)
            s = (vh.sqrt() + self.eps).sqrt()
            Gam = G / (R[:, None] * R[None, :])
            A = Gam * s[:, None] * s[None, :]
            C = _cholesky_jitter(A)
            u = -self.lr * torch.cholesky_solve(mh[:, None], C)[:, 0]
            d = u / R
            r = torch.sqrt(torch.clamp(torch.dot(d, G @ d), min=0))
            if float(r) > self.rho:
                d = d * (self.rho / float(r)); self.cap_hits += 1
            w_new = w + d
            k = 0
            while not ops.in_cone(w_new) and k < 60:
                d = d * 0.5; w_new = w + d; k += 1
            self.backtracks += k
            self.w.data.copy_(w_new.to(self.w.dtype))
            return {'r': float(min(float(r), self.rho)), 'bt': self.backtracks, 'cap': self.cap_hits}
        if self.diag:
            nu = g / (R * R)
            G = None
        else:
            Pi = ops.transfer(w, M); G = Pi * Pi
            if self._fac is None or self.t % self.refresh == 0:
                self._fac = _cholesky_jitter(G)
            nu = torch.cholesky_solve(g[:, None], self._fac)[:, 0]
        zeta = R * nu                                  # frame gradient (g / R for diag=True)
        self.t += 1
        self.m.mul_(self.b1).add_(zeta, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(zeta, zeta, value=1 - self.b2)
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        d = -self.lr * mh / ((vh.sqrt() + self.eps) * R)
        if G is not None:
            r = torch.sqrt(torch.clamp(torch.dot(d, G @ d), min=0))
        else:
            # ||d||_w^2 = tr((L^+ L(d))^2): one dense n x n product with the Green's function, no m x m metric
            X = M @ ops.laplacian(d)
            r = torch.sqrt(torch.clamp((X * X.T).sum(), min=0))
        if float(r) > self.rho:
            d = d * (self.rho / float(r)); self.cap_hits += 1
        w_new = w + d
        k = 0
        while not ops.in_cone(w_new) and k < 60:
            d = d * 0.5; w_new = w + d; k += 1
        self.backtracks += k
        self.w.data.copy_(w_new.to(self.w.dtype))
        return {'r': float(min(float(r), self.rho)), 'bt': self.backtracks, 'cap': self.cap_hits}


class VariogramAdam(KAdam):
    """VariogramAdam, the optimizer of the paper (Algorithm 1; ``make_edge_optimizer('kadam_d', ...)``).

    Adam on the frame gradient g / R with both moments kept in the resistance frame, the frame step taken back to edge
    units, x = u / R, and the Kirchhoff trust region x <- x * min(1, rho / ||x||_w). Every iterate stays in the
    Kirchhoff cone and every step satisfies (1 - rho) L(w) <= L(w + x) <= (1 + rho) L(w), for every step size and every
    gradient.

    Args:
        ops: GraphOps of the graph.
        w: conductances in the Kirchhoff cone (a tensor, e.g. a torch.nn.Parameter), updated in place by step().
        lr: step size in frame units (on a forest, in units of log w); the attribute ``lr`` may be changed by a
            schedule between steps.
        betas, eps: Adam's moment rates and damping (the paper uses (0.9, 0.999) and 1e-16).
        rho: trust radius in (0, 1) (the paper uses 0.5).

    Example:
        opt = VariogramAdam(ops, w, lr=0.3)
        loss = f(w); g, = torch.autograd.grad(loss, w)
        opt.step(g)
    """

    def __init__(self, ops, w, lr, betas=(0.9, 0.999), eps=1e-16, rho=0.5):
        super().__init__(ops, w, lr, betas=betas, eps=eps, rho=rho, diag=True)


class EdgeVariogramAdam:
    """Ablation 'moments in edge units' (``make_edge_optimizer('ours_e', ...)``).

    The diagonal natural gradient nu = g / R^2 is averaged in edge units, v_e = EMA((nu_e R_e)^2),
    delta = -lr * mhat / (sqrt(vhat) + eps), and delta is shortened to local length rho_max. Near the boundary of the
    cone the resistances grow, and a momentum stored in edge units acquires an unbounded local length there.
    natural=True uses the full natural gradient H^{-1} g, and feas_only=True skips the cap when the uncapped step
    stays in the cone (exploratory variants, not reported in the paper).
    """

    def __init__(self, ops, w, lr, betas=(0.9, 0.999), eps=1e-16, damping=True, rho_max=0.5, natural=False,
                 feas_only=False):
        self.ops, self.w, self.lr = ops, w, lr
        self.b1, self.b2 = betas
        self.eps, self.damping, self.rho_max = eps, damping, rho_max
        self.natural, self.feas_only = natural, feas_only
        self.t = 0
        self.m = torch.zeros(ops.m, dtype=ops.dtype, device=ops.device)
        self.v = torch.zeros(ops.m, dtype=ops.dtype, device=ops.device)
        self.backtracks = 0

    def local_norm(self, M, d):
        """||d||_w = sqrt(tr((L^+ L(d))^2)) from the Green's function M at w."""
        X = M @ self.ops.laplacian(d)
        return torch.sqrt(torch.clamp((X * X.T).sum(), min=0))

    @torch.no_grad()
    def step(self, g):
        ops = self.ops
        w = self.w.detach().to(ops.dtype)
        g = g.detach().to(ops.dtype)
        M = ops.green(w)
        R = ops.resistances(w, M)
        if self.natural:
            Pi = ops.transfer(w, M); G = Pi * Pi
            C = _cholesky_jitter(G)
            nu = torch.cholesky_solve(g[:, None], C)[:, 0]
        else:
            nu = g / (R * R)
        self.t += 1
        self.m.mul_(self.b1).add_(nu, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(nu * R, nu * R, value=1 - self.b2)
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        d = -self.lr * mh / (vh.sqrt() + self.eps)
        r = self.local_norm(M, d)
        if self.damping and not (self.feas_only and ops.in_cone(w + d)):
            d = d / max(1.0, float(r) / self.rho_max)   # trust region: local length <= rho_max < 1
        w_new = w + d
        k = 0
        while not ops.in_cone(w_new) and k < 60:
            d = d * 0.5; w_new = w + d; k += 1
        self.backtracks += k
        self.w.data.copy_(w_new.to(self.w.dtype))
        return {'r': float(min(float(r), self.rho_max)), 'bt': self.backtracks}


class NaturalMomentum:
    """Natural-gradient step in the Kirchhoff metric with a trust region (general form; see VariogramAdamN).

        m = beta m + (1 - beta) H(w)^{-1} g;   delta = -lr * m;   delta <- delta / max(1, ||delta||_w / rho_max)

    With beta = 0 and lr equal to the inverse scale of the Hessian, this is Fisher scoring (a damped Newton step) for
    Gaussian-free-field likelihoods. The step factors the m x m metric.

    cap_hits counts the shortened steps; it is None until the first one, as in the run files of the paper.
    """

    cap_hits = None

    def __init__(self, ops, w, lr, beta=0.0, rho_max=0.5):
        self.ops, self.w, self.lr, self.beta, self.rho_max = ops, w, lr, beta, rho_max
        self.m = torch.zeros(ops.m, dtype=ops.dtype, device=ops.device)
        self.backtracks = 0

    @torch.no_grad()
    def step(self, g):
        ops = self.ops
        w = self.w.detach().to(ops.dtype); g = g.detach().to(ops.dtype)
        M = ops.green(w)
        Pi = ops.transfer(w, M); G = Pi * Pi
        C = _cholesky_jitter(G)
        nu = torch.cholesky_solve(g[:, None], C)[:, 0]
        self.m.mul_(self.beta).add_(nu, alpha=1 - self.beta)
        d = -self.lr * self.m
        r = torch.sqrt(torch.clamp(torch.dot(d, G @ d), min=0))
        if float(r) > self.rho_max:
            self.cap_hits = (self.cap_hits or 0) + 1
        d = d / max(1.0, float(r) / self.rho_max)
        w_new = w + d
        k = 0
        while not ops.in_cone(w_new) and k < 60:
            d = d * 0.5; w_new = w + d; k += 1
        self.backtracks += k
        self.w.data.copy_(w_new.to(self.w.dtype))
        return {'r': float(min(float(r), self.rho_max)), 'bt': self.backtracks}


class VariogramAdamN(NaturalMomentum):
    """VariogramAdam-N, the full-metric variant of the paper (``make_edge_optimizer('ours_ng3', ...)``).

    The natural-gradient step x = -lr H(w)^{-1} g in the Kirchhoff metric H = Pi o Pi, shortened to local length at
    most rho = 1/3. For the negative log-likelihood of a Gaussian free field per sample the Hessian is H / 2, so
    lr = 2 makes every step a Fisher-scoring step with a trust region; for an objective whose Hessian is H / s use
    lr = s. The step factors the m x m metric, which is practical up to a few thousand edges.

    Args:
        ops: GraphOps of the graph.
        w: conductances in the Kirchhoff cone, updated in place by step().
        lr: step size (attribute ``lr``).
        rho: trust radius (the paper uses 1/3, the radius of its convergence analysis).
    """

    def __init__(self, ops, w, lr, rho=1.0 / 3.0):
        super().__init__(ops, w, lr, beta=0.0, rho_max=rho)


def kirchhoff_cap(ops, w_old, d, rho):
    """Shorten the step d to local length at most rho in the Kirchhoff metric at w_old (the trust region of
    VariogramAdam given to two baselines in the control experiment)."""
    M = ops.green(w_old)
    X = M @ ops.laplacian(d)
    r = float(torch.sqrt(torch.clamp((X * X.T).sum(), min=0)))
    return d * min(1.0, rho / r) if r > 0 else d


class EdgeAdam:
    """Adam on the raw signed weights (torch.optim.Adam on w).

    mode: 'free' (the caller stops when an iterate leaves the cone), 'backtrack' (halve the step until the new
    iterate passes the Cholesky test of the cone; after 40 halvings the step is dropped) or 'clamp' (set negative
    weights to zero after every step). tr_rho: optional Kirchhoff trust region applied to the Adam step (control).
    """

    def __init__(self, ops, w, lr, mode='free', betas=(0.9, 0.999), eps=1e-8, tr_rho=None):
        self.ops, self.w, self.mode, self.tr_rho = ops, w, mode, tr_rho
        self.opt = torch.optim.Adam([w], lr=lr, betas=betas, eps=eps)

    @torch.no_grad()
    def step(self, g):
        w_old = self.w.detach().clone()
        self.w.grad = g.detach().to(self.w.dtype)
        self.opt.step()
        self.w.grad = None
        if self.tr_rho is not None:
            self.w.data.copy_(w_old + kirchhoff_cap(self.ops, w_old, self.w.data - w_old, self.tr_rho))
        if self.mode == 'clamp':
            self.w.data.clamp_(min=0.0)
        elif self.mode == 'backtrack':
            d = self.w.data - w_old
            k = 0
            while not self.ops.in_cone(w_old + d) and k < 40:
                d.mul_(0.5); k += 1
            if k == 40:
                d.zero_()
            self.w.data.copy_(w_old + d)
        return {}


class LogAdam:
    """Adam on theta = log w (positive weights only): torch.optim.Adam on theta with the gradient w * g.
    tr_rho: optional Kirchhoff trust region on the resulting step in w (control experiment)."""

    def __init__(self, ops, w, lr, betas=(0.9, 0.999), eps=1e-8, tr_rho=None):
        self.ops, self.w, self.tr_rho = ops, w, tr_rho
        self.theta = torch.nn.Parameter(torch.log(w.detach().clamp_min(1e-12)).clone())
        self.opt = torch.optim.Adam([self.theta], lr=lr, betas=betas, eps=eps)

    @torch.no_grad()
    def step(self, g):
        w_old = self.w.detach().clone()
        self.theta.grad = (g.detach() * self.w.detach()).to(self.theta.dtype)
        self.opt.step()
        self.theta.grad = None
        w_new = torch.exp(self.theta.data).to(self.w.dtype)
        if self.tr_rho is not None:
            # a convex combination of two positive vectors stays positive
            w_new = w_old + kirchhoff_cap(self.ops, w_old, w_new - w_old, self.tr_rho)
            self.theta.data.copy_(torch.log(w_new).to(self.theta.dtype))
        self.w.data.copy_(w_new)
        return {}


class DampedNewton:
    """Classical damped Newton on the raw weights for Gaussian-free-field objectives, whose Hessian is
    scale * (Pi o Pi): direction -H_f^{-1} g, Armijo backtracking (c = 1e-4) and a Cholesky test of L(w) + P.
    Needs the objective: set .loss_fn = callable(w) -> float before the first step."""

    def __init__(self, ops, w, scale):
        self.ops, self.w, self.scale = ops, w, scale
        self.loss_fn = None; self.backtracks = 0

    @torch.no_grad()
    def step(self, g):
        ops = self.ops
        w = self.w.detach().to(ops.dtype); g = g.detach().to(ops.dtype)
        M = ops.green(w); Pi = ops.transfer(w, M); G = self.scale * (Pi * Pi)
        C = _cholesky_jitter(G)
        d = -torch.cholesky_solve(g[:, None], C)[:, 0]
        f0 = float(self.loss_fn(w)); slope = float(g @ d); t = 1.0; k = 0
        while k < 60:
            wn = w + t * d
            if ops.in_cone(wn):
                fn = float(self.loss_fn(wn))
                if math.isfinite(fn) and fn <= f0 + 1e-4 * t * slope:
                    break
            t *= 0.5; k += 1
        self.backtracks += k
        if k < 60:
            self.w.data.copy_((w + t * d).to(self.w.dtype))
        return {'bt': self.backtracks}


class LBFGSCone:
    """L-BFGS (memory 10) on the raw weights with Armijo backtracking and a Cholesky test of L(w) + P; the first step
    is scaled to max-norm lr. Needs the objective: set .loss_fn = callable(w) -> float before the first step."""

    def __init__(self, ops, w, lr, mem=10):
        self.ops, self.w, self.lr, self.mem = ops, w, lr, mem
        self.S, self.Y = [], []; self.prev = None; self.loss_fn = None; self.backtracks = 0

    @torch.no_grad()
    def step(self, g):
        ops = self.ops
        w = self.w.detach().to(ops.dtype); g = g.detach().to(ops.dtype)
        if self.prev is not None:
            s_, y_ = w - self.prev[0], g - self.prev[1]
            if float(s_ @ y_) > 1e-12 * float(s_ @ s_) ** 0.5 * float(y_ @ y_) ** 0.5:
                self.S.append(s_); self.Y.append(y_)
                if len(self.S) > self.mem:
                    self.S.pop(0); self.Y.pop(0)
        q = g.clone(); al = []
        for s_, y_ in zip(reversed(self.S), reversed(self.Y)):
            a_ = float(s_ @ q) / float(y_ @ s_); al.append(a_); q -= a_ * y_
        if self.S:
            q *= float(self.S[-1] @ self.Y[-1]) / float(self.Y[-1] @ self.Y[-1])
        else:
            q *= self.lr / max(float(q.abs().max()), 1e-300)
        for (s_, y_), a_ in zip(zip(self.S, self.Y), reversed(al)):
            b_ = float(y_ @ q) / float(y_ @ s_); q += (a_ - b_) * s_
        d = -q
        if float(g @ d) >= 0:                      # safeguard: restart with steepest descent
            self.S, self.Y = [], []; d = -g * (self.lr / max(float(g.abs().max()), 1e-300))
        f0 = float(self.loss_fn(w)); slope = float(g @ d); t = 1.0; k = 0
        while k < 60:
            wn = w + t * d
            if ops.in_cone(wn):
                fn = float(self.loss_fn(wn))
                if math.isfinite(fn) and fn <= f0 + 1e-4 * t * slope:
                    break
            t *= 0.5; k += 1
        self.backtracks += k
        self.prev = (w.clone(), g.clone())
        if k < 60:
            self.w.data.copy_((w + t * d).to(self.w.dtype))
        return {'bt': self.backtracks}


METHODS = {
    'kadam_d': 'VariogramAdam (ours): Adam in the resistance frame, Kirchhoff trust region rho = 0.5',
    'ours_ng3': 'VariogramAdam-N (ours): natural-gradient step, Kirchhoff trust region rho = 1/3',
    'adam': 'Adam on the raw signed weights (the run fails when an iterate leaves the cone)',
    'adam_bt': 'Adam on the raw weights with backtracking into the cone',
    'adam_clamp': 'Adam on the raw weights with clamping at zero',
    'logadam': 'Adam on log-weights (w > 0)',
    'lbfgs_bt': 'L-BFGS with Armijo backtracking and a Cholesky test of the cone',
    'newton_bt': 'damped Newton with Armijo backtracking (lr = scale of the Hessian)',
    'ours_e': 'ablation: Adam moments in edge units',
    'kadam_rho<r>': 'ablation: VariogramAdam with trust radius r (1e9: cone test only)',
    'adam_bt_tr': 'control: Adam with backtracking, steps capped by the Kirchhoff trust region 0.5',
    'logadam_tr': 'control: Adam on log-weights, steps capped by the Kirchhoff trust region 0.5',
    'ours_ng3n': 'VariogramAdam-N with the constant Fisher-scoring step (set by run_teacher.py)',
    'ours_ng': 'VariogramAdam-N with trust radius 0.5 (timings of the cost table, experiments/bench_cost.py)',
    '<baseline>_e16': "adam, adam_bt, adam_clamp, logadam with Adam's epsilon 1e-16",
}
BASELINE_MODES = {'adam': 'free', 'adam_bt': 'backtrack', 'adam_clamp': 'clamp'}


def make_edge_optimizer(name, ops, w, lr):
    """Build the optimizer called `name` in the experiment scripts and result files (see METHODS).

    'newton_bt' reads lr as the scale of the Hessian of the objective; 'lbfgs_bt' and 'newton_bt' also need .loss_fn;
    'fixed' returns None (the conductances are not trained)."""
    if name == 'kadam_d':
        return VariogramAdam(ops, w, lr)
    if name.startswith('kadam_rho'):
        # ablation of VariogramAdam with another trust radius; 1e9 keeps only the test that w stays in the cone
        return VariogramAdam(ops, w, lr, rho=float(name[9:]))
    if name in ('ours_ng3', 'ours_ng3n'):
        # ours_ng3n: Fisher scoring as analysed, with the constant step set by the experiment script
        return VariogramAdamN(ops, w, lr)
    if name == 'ours_ng':
        # the natural-gradient step with trust radius 0.5, timed for the cost table (the radius does not change the cost)
        return NaturalMomentum(ops, w, lr, beta=0.0)
    if name == 'ours_e':
        return EdgeVariogramAdam(ops, w, lr)
    if name.endswith('_e16') and name[:-4] in ('adam', 'adam_bt', 'adam_clamp', 'logadam'):
        base = name[:-4]
        if base == 'logadam':
            return LogAdam(ops, w, lr, eps=1e-16)
        return EdgeAdam(ops, w, lr, BASELINE_MODES[base], eps=1e-16)
    if name == 'newton_bt':
        return DampedNewton(ops, w, scale=lr)
    if name == 'lbfgs_bt':
        return LBFGSCone(ops, w, lr)
    if name == 'adam_bt_tr':
        return EdgeAdam(ops, w, lr, 'backtrack', tr_rho=0.5)
    if name == 'logadam_tr':
        return LogAdam(ops, w, lr, tr_rho=0.5)
    if name in BASELINE_MODES:
        return EdgeAdam(ops, w, lr, BASELINE_MODES[name])
    if name == 'logadam':
        return LogAdam(ops, w, lr)
    if name == 'fixed':
        return None
    raise ValueError(f'unknown method {name!r}; see variogramadam.METHODS')


make = make_edge_optimizer
