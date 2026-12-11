"""Figure 1 of the paper (label fig:overview): overview of Ohm. Self-contained: it reruns the three toy runs.

(a) The Kirchhoff cone of a triangle graph, cut by the plane w1 + w2 + w3 = 1. The cut is the disk circumscribed about
    the simplex (the orthant w >= 0); each of the three caps outside the simplex holds the weights with one negative
    edge. Paths (central projection onto the plane) of Adam, Adam on log-weights and Ohm, all with step size 0.3 and a
    cosine schedule over 600 steps, from w0 = (1.4, 0.7, 1.0) toward the planted model w* = (1.2, 1.0, -0.4), which
    has a negative edge. Adam leaves the cone at its third step, Adam on log-weights stops at w3 = 0, Ohm reaches w*.
(b) One step of Ohm (Algorithm 1) in three stages.
(c) Eigenvalues of L(w_t)^+ L(w_{t+1}) (generalized eigenvalues on the complement of the constants) along the runs of
    (a): every step of Ohm stays in [1 - rho, 1 + rho]; Adam's last step makes the Laplacian indefinite.

Text is typeset by LaTeX (pgf backend, Times via newtx), so the script needs pdflatex with the newtx fonts.

    python figures/fig_overview.py          # writes figures/output/fig_overview.{pdf,png}"""
import os
import numpy as np
import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('KIRCH_FIGURES', os.path.join(HERE, 'output'))   # as in style.py

plt.rcParams.update({
    'pgf.texsystem': 'pdflatex', 'text.usetex': True, 'pgf.rcfonts': False, 'font.family': 'serif',
    'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{newtxmath}\usepackage{xcolor}',
    'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.labelsize': 7, 'lines.solid_capstyle': 'round',
})

# palette (the method colours of figures/style.py)
OHM, ADAM, LOGA = '#0b8a3c', '#cc79a7', '#2f6fd0'
RED, NAVY, GREY, INK = '#be232d', '#1f3a68', '#7d8796', '#1d2330'
CONE, CONE_EDGE = '#e6eef8', '#3a5a8c'
STAGE = [('#2f6fd0', '#edf3fc'), (OHM, '#ebf6ee'), ('#c77d12', '#fdf3e3')]   # (accent, fill) of the three stages

# ------------------------------------------------------------------ toy problem: the triangle graph
EDGES = [(0, 1), (1, 2), (0, 2)]
B = np.zeros((3, 3))
for k, (i, j) in enumerate(EDGES):
    B[k, i], B[k, j] = 1.0, -1.0
J = np.ones((3, 3)) / 3


def lap(w):
    return B.T @ np.diag(w) @ B


def green(w):
    return np.linalg.inv(lap(w) + J) - J


def inside(w):
    return w.sum() > 0 and w[0] * w[1] + w[1] * w[2] + w[0] * w[2] > 0


def resist(w):
    return np.einsum('ij,jk,ik->i', B, green(w), B)


def metric(w):
    P = B @ green(w) @ B.T
    return P * P


W_STAR = np.array([1.2, 1.0, -0.4])
W0 = np.array([1.4, 0.7, 1.0])
LR, T, RHO = 0.3, 600, 0.5


def run(method):
    """Adam ('adam'), Adam on log-weights ('log') or Ohm ('ohm') on f(w) = <w, R(w*)> - log T(w)."""
    r_star = resist(W_STAR)
    w, th = W0.copy(), np.log(W0)
    mom, var, path = np.zeros(3), np.zeros(3), [W0.copy()]
    for t in range(1, T + 1):
        g = r_star - resist(w)
        eta = LR * 0.5 * (1 + np.cos(np.pi * (t - 1) / T))
        if method == 'log':
            g = g * w
        elif method == 'ohm':
            r = resist(w)
            g = g / r
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        u = -eta * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-16)
        if method == 'adam':
            w = w + u
        elif method == 'log':
            th = th + u
            w = np.exp(th)
        else:
            x = u / r
            x = x * min(1.0, RHO / np.sqrt(x @ metric(w) @ x))
            w = w + x
        path.append(w.copy())
        if not inside(w):
            break
    return np.array(path)


PATHS = {m: run(m) for m in ['adam', 'log', 'ohm']}
assert not inside(PATHS['adam'][-1]) and all(inside(w) for w in PATHS['adam'][:-1])
assert all(inside(w) for w in PATHS['ohm']) and all(inside(w) for w in PATHS['log'])
assert np.abs(PATHS['ohm'][-1] - W_STAR).max() < 1e-3 * np.abs(W_STAR).max()
assert PATHS['log'][-1][2] < 1e-2


def proj(W):
    """Central projection onto the plane w1 + w2 + w3 = 1, in orthonormal coordinates of that plane."""
    W = np.atleast_2d(W)
    S = W / W.sum(1, keepdims=True)
    return np.c_[(S[:, 0] - S[:, 1]) / np.sqrt(2), (S[:, 0] + S[:, 1] - 2 * S[:, 2]) / np.sqrt(6)]


def step_eigs(path):
    """Generalized eigenvalues of (L(w_{t+1}), L(w_t)) on the complement of the constants, one pair per step."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        Q = np.linalg.qr(np.c_[np.ones(3), np.eye(3)[:, :2]])[0][:, 1:]
        La, Lb = Q.T @ lap(a) @ Q, Q.T @ lap(b) @ Q
        out.append(np.sort(np.linalg.eigvals(np.linalg.solve(La, Lb)).real))
    return np.array(out)


# ------------------------------------------------------------------ layout (inches)
FW, FH = 6.75, 1.86
fig = plt.figure(figsize=(FW, FH))


def axes_in(x, y, w, h, **kw):
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)


def title(x, letter, text):
    fig.text(x / FW, 1.0 - 0.02 / FH, r'\textbf{(%s)} %s' % (letter, text), ha='left', va='top', fontsize=8)


# ================================================================== (a) the cone of a triangle
title(0.02, 'a', r'Signed weights of a triangle')
ax = axes_in(0.0, 0.0, 2.02, 1.66)
ax.set_xlim(-1.03, 1.27)
ax.set_ylim(-0.93, 0.96)
ax.set_aspect('equal')
ax.axis('off')
rad = np.sqrt(2 / 3)
th = np.linspace(0, 2 * np.pi, 400)
ax.fill(rad * np.cos(th), rad * np.sin(th), color=CONE, lw=0, zorder=0)
ax.plot(rad * np.cos(th), rad * np.sin(th), color=CONE_EDGE, lw=0.9, zorder=1)
V = proj(np.eye(3))
ax.add_patch(Polygon(V, closed=True, fc='white', ec='none', zorder=1))
ax.add_patch(Polygon(V, closed=True, fc='none', ec=GREY, lw=0.6, ls=(0, (3, 2)), zorder=2))
ax.text(-0.74, 0.60, r'$\mathcal{K}$', color=CONE_EDGE, fontsize=10, ha='center', va='center')
ax.text(0.0, -0.40, r'$w\geq 0$', color=GREY, fontsize=7, ha='center', va='center')
ax.text(-0.36, 0.56, r'$w_3<0$', color=CONE_EDGE, fontsize=6.5, ha='center', va='center')

# triangle-graph glyph: the third edge is the negative one
gx, gy, gs = -0.92, -0.78, 0.13
nodes = np.array([[0, 0], [2 * gs, 0], [gs, 1.7 * gs]]) + [gx, gy]
for (i, j), sty in zip([(0, 2), (1, 2), (0, 1)], ['-', '-', (0, (2, 1.4))]):
    ax.plot(*nodes[[i, j]].T, color=INK if sty == '-' else RED, lw=0.8, ls=sty, zorder=3)
for p in nodes:
    ax.add_patch(Circle(p, 0.028, fc='white', ec=INK, lw=0.7, zorder=4))
ax.text(gx + gs, gy - 0.075, r'$w_3$', color=RED, fontsize=6, ha='center', va='top')

Pa, Pl, Po = proj(PATHS['adam']), proj(PATHS['log']), proj(PATHS['ohm'])
# log-Adam creeps along w3 = 0 for hundreds of steps: draw its path until it is within 0.01 of its end point
near = np.linalg.norm(Pl - Pl[-1], axis=1) < 0.01
Pl = np.r_[Pl[:np.argmax(near) + 1], Pl[-1:]]
ax.plot(Pl[:, 0], Pl[:, 1], color=LOGA, lw=0.85, zorder=5)
ax.plot(Po[:, 0], Po[:, 1], color=OHM, lw=1.5, zorder=6)
ax.plot(Pa[:, 0], Pa[:, 1], color=ADAM, lw=1.05, ls=(0, (3.2, 1.6)), zorder=5)
ax.plot(*Pa[-1], marker='x', color=RED, ms=5, mew=1.3, zorder=7)
ax.plot(*Pl[-1], marker='o', color=LOGA, ms=2.4, zorder=7)
ax.plot(*Po[0], marker='o', mfc='white', mec=INK, ms=3.4, mew=0.8, zorder=8)
ax.plot(*proj(W_STAR)[0], marker='*', color=INK, ms=7.5, mew=0, zorder=8)
ax.text(Po[0, 0] - 0.07, Po[0, 1] - 0.03, r'$w_0$', fontsize=7, ha='right', va='center', color=INK)
ax.text(proj(W_STAR)[0, 0] - 0.09, proj(W_STAR)[0, 1] + 0.035, r'$w_\star$', fontsize=7, ha='right', va='center',
        color=INK)
ax.text(Pa[-1, 0] + 0.07, Pa[-1, 1] - 0.005, r'leaves $\mathcal{K}$', color=RED, fontsize=6.5, ha='left', va='center')
# direct labels of the three paths
ax.text(0.645, 0.025, r'Adam', color=ADAM, fontsize=7, ha='center', va='top')
ax.text(-0.13, 0.27, r'log-Adam', color=LOGA, fontsize=7, ha='right', va='center')
ax.text(0.17, 0.535, r'\textbf{Ohm}', color=OHM, fontsize=7, ha='left', va='center')


# ================================================================== (b) one step of Ohm
title(2.18, 'b', r'One step of Ohm')
bx = axes_in(2.18, 0.0, 2.80, 1.66)
bx.set_xlim(0, 2.80)
bx.set_ylim(0, 1.66)
bx.axis('off')

ROWS = [
    (r'Effective resistances',
     r'$R_e=b_e^{\top}L(w_t)^{+}\,b_e$',
     r'one Cholesky factorization of $L(w_t)$'),
    (r'Adam in resistance units',
     r'$u_t=\mathrm{Adam}\bigl(g_t/R\bigr)$',
     r'step and moments kept in resistance units'),
    (r'Spectral trust region',
     r'$w_{t+1}=w_t+c_t\,u_t/R$',
     r'$c_t=\min\bigl(1,\rho/\lVert u_t/R\rVert_{w_t}\bigr)$'),
]
row_h, gap, top = 0.47, 0.085, 1.60
icon_w = 0.58
for k, (name, formula, note) in enumerate(ROWS):
    accent, fill = STAGE[k]
    y0 = top - (k + 1) * row_h - k * gap
    bx.add_patch(FancyBboxPatch((0.04, y0), 2.72, row_h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=fill, ec=accent, lw=0.6, alpha=1.0, zorder=1))
    # badge + title
    bx.add_patch(Circle((icon_w + 0.16, y0 + row_h - 0.115), 0.058, fc=accent, ec='none', zorder=3))
    bx.text(icon_w + 0.16, y0 + row_h - 0.118, r'\textbf{%d}' % (k + 1), color='white', fontsize=6, ha='center',
            va='center', zorder=4)
    bx.text(icon_w + 0.27, y0 + row_h - 0.115, r'\textbf{%s}' % name, color=accent, fontsize=7.2, ha='left',
            va='center', zorder=3)
    bx.text(icon_w + 0.16, y0 + 0.205, formula, color=INK, fontsize=7.6, ha='left', va='center', zorder=3)
    bx.text(icon_w + 0.16, y0 + 0.075, note, color='#5b6472', fontsize=6.2, ha='left', va='center', zorder=3)
    if k < 2:
        bx.add_patch(FancyArrowPatch((0.33, y0 - 0.005), (0.33, y0 - gap + 0.005), arrowstyle='-|>,head_length=2.2,head_width=1.4',
                                     color='#8b93a1', lw=0.7, zorder=2, shrinkA=0, shrinkB=0))
    cx, cy = 0.33, y0 + row_h / 2
    if k == 0:      # a triangle graph whose bottom edge is a resistor
        pts = np.array([[cx - 0.17, cy - 0.11], [cx + 0.17, cy - 0.11], [cx, cy + 0.13]])
        bx.plot(*pts[[0, 2]].T, color='#9aa3b2', lw=0.8, zorder=3)
        bx.plot(*pts[[1, 2]].T, color='#9aa3b2', lw=0.8, zorder=3)
        zz_x = np.linspace(cx - 0.17, cx + 0.17, 13)
        zz_y = cy - 0.11 + np.r_[0, 0, 0.035, -0.035, 0.035, -0.035, 0.035, -0.035, 0.035, -0.035, 0.035, 0, 0][:13] * 0.9
        bx.plot(zz_x, zz_y, color=accent, lw=0.95, zorder=3, solid_joinstyle='miter')
        for p in pts:
            bx.add_patch(Circle(p, 0.03, fc='white', ec=INK, lw=0.7, zorder=4))
    elif k == 1:    # gradient bars -> rescaled bars
        hs_g = np.array([0.12, -0.04, 0.025, -0.09])
        hs_y = np.array([0.085, -0.075, 0.07, -0.08])
        base = cy + 0.025
        for i, h in enumerate(hs_g):
            bx.add_patch(plt.Rectangle((cx - 0.235 + i * 0.045, base), 0.032, h, fc='#a3abb8', ec='none', zorder=3))
        for i, h in enumerate(hs_y):
            bx.add_patch(plt.Rectangle((cx + 0.06 + i * 0.045, base), 0.032, h, fc=accent, ec='none', zorder=3))
        bx.plot([cx - 0.245, cx - 0.04], [base, base], color='#6b7380', lw=0.5, zorder=4)
        bx.plot([cx + 0.05, cx + 0.255], [base, base], color='#6b7380', lw=0.5, zorder=4)
        bx.add_patch(FancyArrowPatch((cx - 0.028, base), (cx + 0.042, base), arrowstyle='-|>,head_length=1.6,head_width=1.0',
                                     color=INK, lw=0.5, zorder=4, shrinkA=0, shrinkB=0))
        bx.text(cx - 0.14, cy - 0.155, r'$g_t$', color='#6b7380', fontsize=6.2, ha='center', va='center')
        bx.text(cx + 0.155, cy - 0.155, r'$g_t/R$', color=accent, fontsize=6.2, ha='center', va='center')
    else:           # Dikin ellipse with a clipped step
        bx.add_patch(Ellipse((cx - 0.03, cy), 0.40, 0.25, angle=18, fc='white', ec=accent, lw=0.9, zorder=3))
        d = np.array([np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))])
        bx.plot([cx - 0.03 + 0.19 * d[0], cx - 0.03 + 0.33 * d[0]], [cy + 0.19 * d[1], cy + 0.33 * d[1]], color='#9aa3b2',
                lw=0.7, ls=(0, (1.2, 1.2)), zorder=3)
        bx.add_patch(FancyArrowPatch((cx - 0.03, cy), (cx - 0.03 + 0.185 * d[0], cy + 0.185 * d[1]),
                                     arrowstyle='-|>,head_length=2.4,head_width=1.5', color=accent, lw=0.9, zorder=4,
                                     shrinkA=0, shrinkB=0))
        bx.add_patch(Circle((cx - 0.03, cy), 0.018, fc=INK, ec='none', zorder=5))
        bx.text(cx - 0.05, cy - 0.065, r'$w_t$', color=INK, fontsize=6, ha='center', va='top', zorder=5)
        bx.text(cx - 0.03 + 0.10 * d[0] - 0.005, cy + 0.10 * d[1] + 0.03, r'$\rho$', color=accent, fontsize=6.5,
                ha='center', va='bottom', zorder=5)

# ================================================================== (c) every step is a spectral approximation
title(5.25, 'c', r'Spectral change per step')
cxa = axes_in(5.56, 0.30, 1.13, 1.28)
ea, eo = step_eigs(PATHS['adam']), step_eigs(PATHS['ohm'])
NS = 16
t_o = np.arange(1, NS + 1)
cxa.axhspan(1 - RHO, 1 + RHO, color='#e5f3e9', lw=0, zorder=0)
for yv in (1 - RHO, 1 + RHO):
    cxa.axhline(yv, color=OHM, lw=0.6, ls=(0, (2.5, 1.5)), zorder=1)
cxa.axhline(0, color='#9aa3b2', lw=0.6, zorder=1)
cxa.fill_between(t_o, eo[:NS, 0], eo[:NS, 1], color=OHM, alpha=0.28, lw=0, zorder=2)
cxa.plot(t_o, eo[:NS, 0], color=OHM, lw=1.2, zorder=3)
cxa.plot(t_o, eo[:NS, 1], color=OHM, lw=1.2, zorder=3)
t_a = np.arange(1, len(ea) + 1)
for j in range(2):
    cxa.plot(t_a, ea[:, j], color=ADAM, lw=0.8, ls=(0, (2.5, 1.4)), marker='v', ms=3.2, mfc='white', mec=ADAM, mew=0.8,
             zorder=4)
neg = ea[-1, 0]
cxa.plot(t_a[-1], neg, marker='x', color=RED, ms=5, mew=1.3, zorder=6)
cxa.text(t_a[-1] + 0.9, neg, r'indefinite', color=RED, fontsize=6.5, ha='left', va='center')
cxa.text(NS + 0.3, 1 + RHO + 0.06, r'$1+\rho$', color=OHM, fontsize=6.5, ha='right', va='bottom')
cxa.text(NS + 0.3, 1 - RHO - 0.06, r'$1-\rho$', color=OHM, fontsize=6.5, ha='right', va='top')
cxa.text(11.0, 1.31, r'\textbf{Ohm}', color=OHM, fontsize=7, ha='center', va='center', zorder=5)
cxa.text(t_a[-1] + 0.8, 0.26, r'Adam', color=ADAM, fontsize=7, ha='left', va='center')
cxa.set_xlim(0.5, NS + 0.5)
lo = min(neg, 0) - 0.25
cxa.set_ylim(lo, 1.85)
cxa.set_xticks([1, 5, 10, 15])
cxa.set_yticks([0, 0.5, 1, 1.5])
cxa.set_yticklabels([r'$0$', r'$0.5$', r'$1$', r'$1.5$'])
cxa.set_xlabel(r'step $t$', labelpad=1.5)
cxa.set_ylabel(r'$\lambda\bigl(L(w_t)^{+}L(w_{t+1})\bigr)$', labelpad=2, fontsize=7)
for s in ('top', 'right'):
    cxa.spines[s].set_visible(False)
cxa.tick_params(pad=1.5)

os.makedirs(OUT, exist_ok=True)
pdf = os.path.join(OUT, 'fig_overview.pdf')
fig.savefig(pdf)
try:                                    # PNG for the README (assets/ohm_overview.png)
    import fitz                         # PyMuPDF
    fitz.open(pdf)[0].get_pixmap(dpi=300).save(pdf[:-4] + '.png')
except ImportError:
    fig.savefig(pdf[:-4] + '.png', dpi=300)   # the pgf backend converts with pdftocairo or Ghostscript
print('Adam leaves K at step', len(PATHS['adam']) - 1, '; its last step has eigenvalues', np.round(ea[-1], 3))
print('Ohm step eigenvalues in [%.3f, %.3f] over all %d steps' % (eo.min(), eo.max(), len(eo)))
print('log-Adam ends at', np.round(PATHS['log'][-1], 4), '; Ohm ends at', np.round(PATHS['ohm'][-1], 4))
