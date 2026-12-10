"""Overview figure of the README: one VariogramAdam update, its geometry and its guarantees.

Writes assets/variogramadam_update.png. Needs only numpy and matplotlib.

The geometry panel is computed, not drawn by hand. On a triangle the Kirchhoff cone is {w : w1 w2 + w2 w3 + w3 w1 > 0,
w1 + w2 + w3 > 0}; on the plane w1 + w2 + w3 = 3 it is the disk of radius sqrt(6) around (1, 1, 1), which circumscribes
the slice of the nonnegative orthant. Both methods fit the likelihood f(w) = <w, e> - log T(w) of a planted model with
one negative edge, restricted to that plane (gradients and steps projected onto it), from the same start and with the
same step size: Adam on the raw weights, and VariogramAdam (resistance frame and trust region of local length rho).
The ellipses are trust regions {w + x : x^T H(w) x <= rho^2} of the iterates, with H = Pi o Pi the Hessian of
-log T; the dashed one is the Dikin ellipse (radius 1), which lies inside the cone.

usage: python figures/fig_readme.py
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'assets')

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stix',
})

# one hue per kind of quantity; green is the VariogramAdam green of the paper's plots
BLUE = dict(edge='#2f6db5', fill='#eef4fb', dark='#1d4a85', cell='#2f6db5')      # weights, Laplacian
ORANGE = dict(edge='#d9822b', fill='#fdf3e7', dark='#9a5512', cell='#e8963f')    # resistances
GREEN = dict(edge='#0b8a3c', fill='#eaf6ee', dark='#07612a', cell='#18a04f')     # frame quantities
PURPLE = dict(edge='#7b4fb0', fill='#f4eefa', dark='#55327f', cell='#8e63c4')    # Adam moments
TEAL = dict(edge='#0d6c75', fill='#e6f3f4', dark='#084b51', cell='#13838d')      # the step
GREY = dict(edge='#8a8a8a', fill='#f5f5f5', dark='#4a4a4a', cell='#8f8f8f')      # raw gradient
RED = '#be232d'
NAVY = '#0a0d2c'
INK = '#1f1f1f'
MUTED = '#555555'

# shades of the illustrative vectors and matrices (fixed, so that the figure is the same on every run)
G_RAW = np.array([0.55, 1.00, 0.30, 0.80, 0.15, 0.65])
RES = np.array([0.95, 0.35, 0.60, 0.25, 0.80, 0.50])
GAMMA = np.array([0.30, 1.00, 0.25, 1.00, 0.10, 0.70])
MOM1 = np.array([0.35, 0.90, 0.30, 0.95, 0.15, 0.60])
MOM2 = np.array([0.25, 0.85, 0.20, 0.90, 0.10, 0.45])
UPD = np.array([0.55, 0.85, 0.60, 0.90, 0.35, 0.80])
STEP = np.array([0.30, 1.00, 0.55, 1.00, 0.20, 0.85])
LAP = np.array([[1.0, .35, .20, .55, .10, .30], [.35, 1.0, .40, .15, .45, .10], [.20, .40, 1.0, .30, .15, .50],
                [.55, .15, .30, 1.0, .35, .20], [.10, .45, .15, .35, 1.0, .40], [.30, .10, .50, .20, .40, 1.0]])
CHOL = np.array([[1.0, 0, 0, 0, 0, 0], [.45, .9, 0, 0, 0, 0], [.30, .50, .85, 0, 0, 0], [.65, .25, .40, .8, 0, 0],
                 [.20, .55, .25, .45, .75, 0], [.35, .20, .60, .30, .50, .7]])


# ------------------------------------------------------------------------------------------------ drawing helpers
def panel(ax, x, y, w, h, c, title, sub=None):
    """rounded panel with a bold title and a light subtitle, as in the method figures of the companion papers"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', lw=1.6,
                                ec=c['edge'], fc=c['fill'], zorder=1))
    t = ax.text(x + 0.15, y + h - 0.16, title, ha='left', va='top', fontsize=13.5, weight='bold', color=c['dark'],
                zorder=5)
    if sub:
        ax.figure.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        ax.text(bb.x1 + 0.09, y + h - 0.175, sub, ha='left', va='top', fontsize=11, color=c['edge'], zorder=5)


def eqbox(ax, x, y, w, h, c, lines, size=12.5):
    """white box of equations, one centred line each"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.08', lw=1.0,
                                ec=c['edge'], fc='white', zorder=2))
    n = len(lines)
    gap = h / (n + 0.4)
    y0 = y + h / 2 + gap * (n - 1) / 2
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y0 - i * gap, s, ha='center', va='center', fontsize=size, color=INK, zorder=5)


def cells(ax, x, y, vals, c, size=0.17, label=None):
    """a vector drawn as a column of cells; the shade is the size of the entry"""
    n = len(vals)
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x, y + (n - 1 - i) * size), size, size, fc=c['cell'], alpha=0.18 + 0.82 * float(v),
                               ec='white', lw=1.0, zorder=3))
    ax.add_patch(Rectangle((x, y), size, n * size, fc='none', ec=c['dark'], lw=0.9, zorder=4))
    if label:
        ax.text(x + size / 2, y - 0.13, label, ha='center', va='top', fontsize=12.5, color=INK, zorder=5)


def matrix(ax, x, y, M, c, size=0.15, neg=None, label=None, lower=False):
    """a matrix drawn as a grid of cells (negative entries in red); lower: only the lower triangle"""
    n = M.shape[0]
    for i in range(n):
        for j in range(n):
            if lower and j > i:
                continue
            col = RED if (neg is not None and neg[i, j]) else c['cell']
            ax.add_patch(Rectangle((x + j * size, y + (n - 1 - i) * size), size, size, fc=col,
                                   alpha=0.15 + 0.85 * M[i, j], ec='white', lw=0.8, zorder=3))
    if lower:   # staircase outline of the lower triangle
        pts = [(x, y + n * size), (x, y), (x + n * size, y)]
        for k in range(n, 0, -1):
            pts += [(x + k * size, y + (n - k + 1) * size), (x + (k - 1) * size, y + (n - k + 1) * size)]
        ax.add_patch(Polygon(pts, closed=True, fc='none', ec=c['dark'], lw=0.9, zorder=4))
    else:
        ax.add_patch(Rectangle((x, y), n * size, n * size, fc='none', ec=c['dark'], lw=0.9, zorder=4))
    if label:
        ax.text(x + n * size / 2, y - 0.13, label, ha='center', va='top', fontsize=12.5, color=INK, zorder=5)
    return n * size


def arrow(ax, p0, p1, color, lw=2.0, ms=16, ls='-', z=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 zorder=z, shrinkA=0, shrinkB=0))


def op(ax, x, y, s, size=19):
    ax.text(x, y, s, ha='center', va='center', fontsize=size, color=INK, zorder=5)


# ------------------------------------------------------------------------------------------- triangle geometry
INC = np.array([[1, 0, -1], [-1, 1, 0], [0, -1, 1]], float)        # incidence matrix: edges 01, 12, 20
SLICE = np.stack([np.array([1, -1, 0]) / np.sqrt(2), np.array([-1, -1, 2]) / np.sqrt(6)], 1)   # w3 vertex on top


def resistances(w):
    """effective resistances R and the Hessian H = Pi o Pi of -log T at w"""
    Pi = INC.T @ np.linalg.pinv(INC @ np.diag(w) @ INC.T) @ INC
    return np.diag(Pi).copy(), Pi * Pi


def in_cone(w):
    return w[0] * w[1] + w[1] * w[2] + w[2] * w[0] > 0 and w.sum() > 0


def fit(method, w0, e, eta, steps=300, rho=0.5, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on the raw weights ('adam') or VariogramAdam ('ours') on the plane sum(w) = sum(w0); stops on leaving K"""
    w, m, v, path = w0.copy(), np.zeros(3), np.zeros(3), [w0.copy()]
    for t in range(1, steps + 1):
        R, H = resistances(w)
        g = e - R
        g -= g.mean()                                                    # gradient of f on the plane
        gam = g / R if method == 'ours' else g                           # resistance frame
        m = b1 * m + (1 - b1) * gam
        v = b2 * v + (1 - b2) * gam ** 2
        u = -eta * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if method == 'ours':
            x = u / R
            x -= x.mean()
            w = w + min(1.0, rho / np.sqrt(x @ H @ x)) * x               # trust region of local length rho
        else:
            w = w + (u - u.mean())
        path.append(w.copy())
        if not in_cone(w):
            break
    return np.array(path)


def geometry(ax, cx, cy, s, rho=0.5):
    """the plane w1 + w2 + w3 = 3 centred at (cx, cy), s inches per unit of w"""
    def P(w):
        z = (np.atleast_2d(w) - 1.0) @ SLICE
        return np.c_[cx + s * z[:, 0], cy + s * z[:, 1]]

    R6 = np.sqrt(6.0)
    ax.add_patch(Circle((cx, cy), s * R6, fc='#dbe8f6', ec=BLUE['edge'], lw=1.7, zorder=2))
    ax.add_patch(Polygon(P(np.eye(3) * 3), closed=True, fc='white', ec='#7a7a7a', lw=1.2, ls=(0, (4, 2.5)),
                         zorder=3))
    ax.text(cx - s * R6 * 0.80, cy + s * R6 * 0.80, r'$\mathcal{K}$', ha='center', va='center', fontsize=18,
            color=BLUE['dark'], zorder=5)
    ax.text(*P([0.51, 0.51, 1.98])[0], r'$w\geq0$', ha='center', va='center', fontsize=12.5, color=MUTED,
            zorder=5)

    w0 = np.array([0.6, 1.3, 1.1])                                       # start, in the orthant
    w_hat = np.array([2.0, 1.8, -0.8])                                   # planted model, edge 20 negative
    e, _ = resistances(w_hat)                                            # edge energies of the planted model
    eta = 0.2
    A = fit('adam', w0, e, eta)
    O = fit('ours', w0, e, eta)
    assert not in_cone(A[-1]) and all(in_cone(w) for w in O) and np.abs(O[-1] - w_hat).max() < 1e-6

    # trust regions of every third iterate while it moves: they shrink and flatten towards the boundary
    marked = (0, 3, 6, 9)
    for k in marked:
        _, H = resistances(O[k])
        lam, V = np.linalg.eigh(SLICE.T @ H @ SLICE)
        ang = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
        ax.add_patch(Ellipse(P(O[k])[0], 2 * s * rho / np.sqrt(lam[0]), 2 * s * rho / np.sqrt(lam[1]), angle=ang,
                             fc=GREEN['cell'], alpha=0.20, ec=GREEN['edge'], lw=0.8, zorder=4))
    pa, po = P(A), P(O)
    ax.plot(pa[:, 0], pa[:, 1], color=RED, lw=1.5, ls=(0, (3.5, 1.8)), marker='o', ms=3.2, zorder=6)
    ax.plot(*pa[-1], marker='x', ms=11, mew=2.6, color=RED, zorder=8)
    ax.plot(po[:, 0], po[:, 1], color=GREEN['dark'], lw=2.3, zorder=7, solid_capstyle='round',
            solid_joinstyle='round')
    ax.plot(po[list(marked[1:]), 0], po[list(marked[1:]), 1], 'o', ms=4.2, color=GREEN['dark'], mec='white',
            mew=0.6, zorder=8)
    ax.plot(*P(w_hat)[0], marker='*', ms=17, color=NAVY, mec='white', mew=0.8, zorder=9)
    ax.plot(*P(w0)[0], 'o', ms=7, color=INK, mec='white', mew=0.8, zorder=9)
    x0, y0 = P(w0)[0]
    ax.text(x0 - 0.11, y0 + 0.02, r'$w_0$', ha='right', va='center', fontsize=13.5, color=INK, zorder=9)
    xh, yh = P(w_hat)[0]
    ax.text(xh + 0.06, yh + 0.19, r'$\hat w$', ha='left', va='center', fontsize=13.5, color=NAVY, zorder=9)
    return eta, rho


def legend_item(ax, x, y, kind, text, color=INK, bold=False):
    if kind == 'disk':
        ax.add_patch(Circle((x + 0.10, y), 0.085, fc='#dbe8f6', ec=BLUE['edge'], lw=1.2, zorder=4))
    elif kind == 'orthant':
        ax.add_patch(Polygon([(x, y - 0.075), (x + 0.20, y - 0.075), (x + 0.10, y + 0.095)], closed=True, fc='white',
                             ec='#7a7a7a', lw=1.1, ls=(0, (2.5, 1.5)), zorder=4))
    elif kind == 'ellipse':
        ax.add_patch(Ellipse((x + 0.10, y), 0.22, 0.13, fc=GREEN['cell'], alpha=0.22, ec=GREEN['edge'], lw=1.0,
                             zorder=4))
    elif kind == 'ours':
        ax.plot([x - 0.02, x + 0.22], [y, y], color=GREEN['dark'], lw=2.3, marker='o', ms=2.8, zorder=4,
                markevery=[0, 1])
    elif kind == 'adam':
        ax.plot([x - 0.02, x + 0.22], [y, y], color=RED, lw=1.5, ls=(0, (3, 1.6)), zorder=4)
        ax.plot(x + 0.22, y, marker='x', ms=8, mew=2.2, color=RED, zorder=5)
    elif kind == 'star':
        ax.plot(x + 0.10, y, marker='*', ms=14, color=NAVY, mec='white', mew=0.6, zorder=5)
    ax.text(x + 0.34, y, text, va='center', ha='left', fontsize=12, color=color, zorder=5,
            weight='bold' if bold else 'normal')


# ----------------------------------------------------------------------------------------------------- figure
def main():
    W, Hfig = 13.6, 6.96
    fig = plt.figure(figsize=(W, Hfig), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, Hfig); ax.set_aspect('equal'); ax.axis('off')

    # --------------------------------------------------------------------------------------- top row: one step
    top, h = 3.78, 3.08
    xs = [0.12, 2.83, 5.54, 8.25, 10.96]
    w_ = 2.52
    yv = top + 1.25                       # bottom of the vectors

    c = BLUE
    panel(ax, xs[0], top, w_, h, c, 'Signed weights', '(iterate)')
    nodes = np.array([[0.45, 1.85], [1.25, 2.25], [2.05, 1.85], [2.05, 1.05], [1.25, 0.70], [0.45, 1.05]])
    nodes = nodes * [0.95, 0.9] + [xs[0] + 0.12, top + 0.42]
    edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1), (0, 3, -1), (1, 4, 1), (2, 5, 1)]
    for i, j, sgn in edges:
        ax.plot(*zip(nodes[i], nodes[j]), color=RED if sgn < 0 else BLUE['edge'], lw=2.6 if sgn < 0 else 1.9,
                ls=(0, (3, 1.6)) if sgn < 0 else '-', zorder=3, solid_capstyle='round')
    for p in nodes:
        ax.add_patch(Circle(p, 0.095, fc='white', ec=BLUE['dark'], lw=1.4, zorder=4))
    ax.text(*(0.5 * (nodes[0] + nodes[3]) + [0.08, 0.13]), r'$w_e<0$', fontsize=12, color=RED, ha='left', zorder=6,
            bbox=dict(boxstyle='round,pad=0.12', fc=c['fill'], ec='none'))
    eqbox(ax, xs[0] + 0.12, top + 0.12, w_ - 0.24, 0.80, c,
          [r'$L(w)=\sum_e w_e\,b_eb_e^{\top}$', r'$L(w_t)\succ 0$ on $\mathbf{1}^{\perp}$'])

    c = ORANGE
    panel(ax, xs[1], top, w_, h, c, 'Resistances', '(one Cholesky)')
    neg = np.zeros((6, 6), bool); neg[0, 3] = neg[3, 0] = True
    s0 = matrix(ax, xs[1] + 0.24, top + 1.33, LAP, BLUE, size=0.14, neg=neg, label=r'$L(w_t)$')
    arrow(ax, (xs[1] + 0.24 + s0 + 0.08, top + 1.33 + s0 / 2), (xs[1] + 0.24 + s0 + 0.42, top + 1.33 + s0 / 2),
          ORANGE['edge'], lw=1.6, ms=12)
    matrix(ax, xs[1] + 0.24 + s0 + 0.52, top + 1.33, CHOL, ORANGE, size=0.14, label=r'$C$', lower=True)
    eqbox(ax, xs[1] + 0.12, top + 0.12, w_ - 0.24, 0.80, c,
          [r'$R_{t,e}=b_e^{\top}L(w_t)^{+}b_e$', r'$=\mathbb{E}_{w_t}(x_{e^+}-x_{e^-})^2$'])

    c = GREEN
    panel(ax, xs[2], top, w_, h, c, 'Resistance frame', '(gradient)')
    cells(ax, xs[2] + 0.36, yv, G_RAW, GREY, label=r'$g_t$')
    op(ax, xs[2] + 0.83, yv + 0.51, r'$\oslash$')
    cells(ax, xs[2] + 1.11, yv, RES, ORANGE, label=r'$R_t$')
    op(ax, xs[2] + 1.58, yv + 0.51, r'$=$')
    cells(ax, xs[2] + 1.86, yv, GAMMA, GREEN, label=r'$\gamma_t$')
    eqbox(ax, xs[2] + 0.12, top + 0.12, w_ - 0.24, 0.80, c,
          [r'$\gamma_t=g_t/R_t$', r'tree: $\gamma_e=\partial f/\partial\log w_e$'])

    c = PURPLE
    panel(ax, xs[3], top, w_, h, c, 'Adam in the frame')
    cells(ax, xs[3] + 0.36, yv, MOM1, PURPLE, label=r'$m_t$')
    cells(ax, xs[3] + 0.88, yv, MOM2, PURPLE, label=r'$v_t$')
    arrow(ax, (xs[3] + 1.20, yv + 0.51), (xs[3] + 1.72, yv + 0.51), PURPLE['edge'], lw=1.6, ms=12)
    cells(ax, xs[3] + 1.86, yv, UPD, PURPLE, label=r'$u_t$')
    eqbox(ax, xs[3] + 0.12, top + 0.12, w_ - 0.24, 0.80, c,
          [r'$m_t,\ v_t$ from $\gamma_t,\ \gamma_t^2$', r'$u_t=-\eta_t\,\hat m_t/(\hat v_t^{1/2}+\epsilon)$'])

    c = TEAL
    panel(ax, xs[4], top, w_, h, c, 'Trust region', '(step)')
    cells(ax, xs[4] + 0.36, yv, UPD, PURPLE, label=r'$u_t$')
    op(ax, xs[4] + 0.83, yv + 0.51, r'$\oslash$')
    cells(ax, xs[4] + 1.11, yv, RES, ORANGE, label=r'$R_t$')
    op(ax, xs[4] + 1.58, yv + 0.51, r'$=$')
    cells(ax, xs[4] + 1.86, yv, STEP, TEAL, label=r'$x_t$')
    eqbox(ax, xs[4] + 0.12, top + 0.12, w_ - 0.24, 0.80, c,
          [r'$c_t=\min(1,\ \rho/\Vert x_t\Vert_{w_t})$', r'$w_{t+1}=w_t+c_t\,x_t$'])

    for i in range(4):
        arrow(ax, (xs[i] + w_ + 0.015, top + h / 2), (xs[i + 1] - 0.015, top + h / 2), INK, lw=2.0, ms=17, z=8)

    # loop back to the first panel: the state of the next step
    ax.add_patch(FancyArrowPatch((xs[4] + w_ / 2, top - 0.01), (xs[0] + w_ / 2, top - 0.01),
                                 connectionstyle='bar,fraction=-0.035,angle=0', arrowstyle='-|>', mutation_scale=15,
                                 color=TEAL['edge'], lw=1.8, zorder=6, shrinkA=0, shrinkB=0))
    ax.text((xs[0] + xs[4] + w_) / 2, top - 0.235,
            r'next step:  $(w_{t+1},\ m_t,\ v_t)$,  every $w_{t+1}\in\mathcal{K}$',
            ha='center', va='center', fontsize=12, color=TEAL['dark'], zorder=7,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=TEAL['edge'], lw=1.0))

    # -------------------------------------------------------------------------------- bottom row: why it works
    bot, hb = 0.50, 2.74

    c = BLUE
    panel(ax, 0.12, bot, 4.30, hb, c, 'Every iterate is valid', r'(trust region $\subset\mathcal{K}$)')
    eta, rho = geometry(ax, 1.36, bot + 1.19, 0.425)
    lx = 2.52
    rows = [('disk', r'$\mathcal{K}$ (valid models)', INK, False),
            ('orthant', r'$w\geq0$', INK, False),
            ('ellipse', r'$\Vert x\Vert_{w_t}\leq\rho$', INK, False),
            ('ours', 'VariogramAdam', GREEN['dark'], True),
            ('adam', 'Adam: leaves $\\mathcal{K}$', RED, False),
            ('star', r'planted $\hat w$', INK, False)]
    for i, (kind, text, col, bold) in enumerate(rows):
        legend_item(ax, lx, bot + 2.12 - i * 0.30, kind, text, col, bold)
    ax.text(lx - 0.02, bot + 0.36, r'triangle, plane $w_1+w_2+w_3=3$', va='center', fontsize=10.5, color=MUTED,
            zorder=5)
    ax.text(lx - 0.02, bot + 0.17, r'both with step size $\eta=%.1f$' % eta, va='center', fontsize=10.5,
            color=MUTED, zorder=5)

    c = ORANGE
    xb, wb = 4.56, 4.30
    panel(ax, xb, bot, wb, hb, c, 'Better conditioned', '(two $k$-cliques and a bridge)')
    iax = fig.add_axes([(xb + 0.62) / W, (bot + 0.50) / Hfig, 2.05 / W, 1.58 / Hfig])
    k = np.array([4, 8, 16, 32])
    for yk, col, lab, ls_, bold in ((k ** 2 / 2, '#7a7a7a', r'log-weights: $k^2/2$', '-', False),
                                    (k * 1.0, GREEN['edge'], r'resistance frame: $k$', '-', True),
                                    (np.ones(4), TEAL['edge'], r'Fisher metric: $1$', (0, (4, 2)), False)):
        iax.plot(k, yk, color=col, lw=2.2, ls=ls_, marker='o', ms=4.5)
        iax.text(37, yk[-1], lab, color=col, va='center', ha='left', fontsize=11.5, weight='bold' if bold else 'normal')
    iax.set_xscale('log', base=2); iax.set_yscale('log')
    iax.set_xticks(k); iax.set_xticklabels([str(z) for z in k], fontsize=10)
    iax.set_yticks([1, 10, 100]); iax.set_yticklabels(['1', '10', '100'], fontsize=10)
    iax.minorticks_off()
    iax.set_ylim(0.6, 900); iax.set_xlim(3.4, 37)
    iax.set_xlabel('clique size $k$', fontsize=11, labelpad=1)
    iax.set_ylabel('condition number at the optimum', fontsize=10.5, labelpad=2)
    for sp in ('top', 'right'):
        iax.spines[sp].set_visible(False)
    iax.patch.set_alpha(0)
    iax.tick_params(length=2.5, pad=2)

    c = GREEN
    xc, wc = 9.00, 4.48
    panel(ax, xc, bot, wc, hb, c, 'Guarantees', '(signed weights)')
    items = [r'valid model for every step size $\eta$',
             r'$(1-\rho)L(w_t)\preceq L(w_{t+1})\preceq(1+\rho)L(w_t)$',
             r'trees: $O(\log r_w/\varepsilon)$ sign steps, not $\Omega(r_w/\varepsilon)$',
             'stationarity at Adam’s rate $O(m\\log T/\\sqrt{T})$',
             r'VariogramAdam-N: Fisher scoring, no line search']
    for i, s_ in enumerate(items):
        yy = bot + hb - 0.80 - i * 0.41
        ax.text(xc + 0.25, yy, '✓', fontsize=14, color=GREEN['edge'], va='center', ha='center',
                family='DejaVu Sans', weight='bold', zorder=5)
        ax.text(xc + 0.45, yy, s_, fontsize=12.2, color=INK, va='center', ha='left', zorder=5)

    # --------------------------------------------------------------------------------------- colour legend
    keys = [(BLUE['cell'], BLUE['dark'], 'weights, Laplacian'), (ORANGE['cell'], ORANGE['dark'], 'resistances'),
            (GREY['cell'], GREY['dark'], 'raw gradient'), (GREEN['cell'], GREEN['dark'], 'resistance frame'),
            (PURPLE['cell'], PURPLE['dark'], 'Adam moments'), (TEAL['cell'], TEAL['dark'], 'step'),
            (RED, '#8a1820', 'negative weight'), (None, None, 'computation')]
    widths = []
    for _, _, t in keys:                  # measure the labels, then centre the row
        tt = ax.text(0, 0, t, fontsize=11.5)
        fig.canvas.draw()
        bb = tt.get_window_extent().transformed(ax.transData.inverted())
        widths.append(bb.x1 - bb.x0)
        tt.remove()
    key_w = [0.30 + wt if fc else 0.55 + wt for (fc, _, _), wt in zip(keys, widths)]
    x = (W - sum(key_w) - 0.30 * (len(keys) - 1)) / 2
    for (fc, ec, t), kw in zip(keys, key_w):
        if fc:
            ax.add_patch(Rectangle((x, 0.13), 0.20, 0.20, fc=fc, ec=ec, lw=0.8, alpha=0.9, zorder=4))
            ax.text(x + 0.30, 0.23, t, va='center', ha='left', fontsize=11.5, color=INK, zorder=5)
        else:
            arrow(ax, (x, 0.23), (x + 0.42, 0.23), INK, lw=2.0, ms=15)
            ax.text(x + 0.55, 0.23, t, va='center', ha='left', fontsize=11.5, color=INK, zorder=5)
        x += kw + 0.30

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'variogramadam_update.png'), dpi=200, facecolor='white')
    print('wrote', os.path.join(OUT, 'variogramadam_update.png'), '(step size %.2f, trust radius %.1f)' % (eta, rho))


if __name__ == '__main__':
    main()
