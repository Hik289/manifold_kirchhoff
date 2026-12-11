"""Figure 1 of the paper (label fig:overview): overview of Ohm. Self-contained: it reruns the three toy runs.

    python figures/fig_overview.py          # writes figures/output/fig_overview.{pdf,png}

(a) The Kirchhoff cone of a triangle (a round cone around the diagonal; the orthant w >= 0 is inscribed in it and touches
    it along the coordinate axes), drawn in an oblique view with the axis stretched for legibility, and the paths of
    Adam, Adam on log-weights and Ohm (step size 0.3, cosine schedule) toward a planted model with one negative edge,
    centrally projected onto the slice w1 + w2 + w3 = 3 (the top disk).
(b) One step of Ohm (Algorithm 1) as three stages.
(c) Generalized eigenvalues of (L(w_{t+1}), L(w_t)) on the complement of the constants along the same runs: Ohm stays in
    [1 - rho, 1 + rho]; Adam's fourth step makes the Laplacian indefinite."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path
import matplotlib.patheffects as pe
import style
from style import COLOR, NAVY, FAILRED, GREY, FULL
style.setup()
plt.rcParams.update({'axes.grid': False})

# ------------------------------------------------------------------ the triangle runs (as in fig_theory.py)
E = [(0, 1), (1, 2), (0, 2)]; n = 3; m = 3
B = np.zeros((m, n))
for k, (i, j) in enumerate(E): B[k, i] = 1; B[k, j] = -1
J = np.ones((n, n)) / n
lap = lambda w: B.T @ np.diag(w) @ B
green = lambda w: np.linalg.inv(lap(w) + J) - J
inside = lambda w: np.linalg.eigvalsh(lap(w) + J)[0] > 1e-12
Rv = lambda w: np.einsum('ij,jk,ik->i', B, green(w), B)
Hm = lambda w: (lambda P: P * P)(B @ green(w) @ B.T)
ws = np.array([2.0, 1.4, -0.65]); Rs = Rv(ws)
grad = lambda w: Rs - Rv(w)
RHO = 0.5


def run(meth, lr, T=800):
    w = np.ones(3); path = [w.copy()]; mo = np.zeros(m); v = np.zeros(m); th = np.log(w)
    for t in range(1, T + 1):
        g = grad(w); eta = lr * 0.5 * (1 + np.cos(np.pi * (t - 1) / T))
        if meth == 'adam':
            mo = .9 * mo + .1 * g; v = .999 * v + .001 * g * g
            w = w - eta * (mo / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-12); path.append(w.copy())
            if not inside(w): break
        elif meth == 'logadam':
            gt = g * w; mo = .9 * mo + .1 * gt; v = .999 * v + .001 * gt * gt
            th = th - eta * (mo / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-12); w = np.exp(th)
            path.append(w.copy())
        else:
            r = Rv(w); gam = g / r; mo = .9 * mo + .1 * gam; v = .999 * v + .001 * gam * gam
            x = -eta * (mo / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-12) / r
            ln = np.sqrt(x @ Hm(w) @ x); x = x * min(1, RHO / ln); w = w + x; path.append(w.copy())
    return np.array(path)


LR = 0.3
paths = {mm: run(mm, LR) for mm in ['adam', 'logadam', 'ohm']}
assert not inside(paths['adam'][-1]) and all(inside(w) for w in paths['adam'][:-1])
assert all(inside(w) for w in paths['ohm']) and all(inside(w) for w in paths['logadam'])
Q = np.linalg.qr(np.vstack([np.ones(3), [1, -1, 0], [1, 1, -2]]).T)[0][:, 1:]


def releig(w0, w1):
    Li = np.linalg.inv(np.linalg.cholesky(Q.T @ lap(w0) @ Q))
    return np.sort(np.linalg.eigvalsh(Li @ (Q.T @ lap(w1) @ Q) @ Li.T))


EIG = {mm: np.array([releig(p[t], p[t + 1]) for t in range(len(p) - 1)]) for mm, p in paths.items() if mm != 'logadam'}
print('Adam leaves K at step %d; eigenvalues of its steps:' % (len(paths['adam']) - 1), EIG['adam'].round(3).tolist())
print('Ohm: eigenvalues of all %d steps in [%.3f, %.3f]; final error %.1e' % (
    len(EIG['ohm']), EIG['ohm'].min(), EIG['ohm'].max(), np.linalg.norm(paths['ohm'][-1] - ws)))
print('log-Adam ends at', paths['logadam'][-1].round(4))

# ------------------------------------------------------------------ colours
C_OHM, C_ADAM, C_LOG = COLOR['kadam_d'], COLOR['adam'], COLOR['logadam']
K_EDGE = '#2b4a7a'                     # rim of the cone
K_CAP = '#eef4fb'                      # the slice disk
NN_FILL, NN_EDGE = '#d9e0ea', '#8792a3'
INK = '#1f2430'
CARD = [('#eef4fb', '#3d6fb0'), ('#eaf6ee', C_OHM), ('#fdf4e6', '#c98a1b')]   # fill, edge of the three stages
HALO = [pe.withStroke(linewidth=2.2, foreground='white')]

fig = plt.figure(figsize=(FULL, 2.08))
# panel boxes in figure inches: (left, bottom, width, height)
W, H = FULL, 2.08


def ax_in(l, b, w, h, **kw):
    return fig.add_axes([l / W, b / H, w / W, h / H], **kw)


def title(x, y, letter, text):
    fig.text(x / W, y / H, r'$\bf{(' + letter + r')}$ ' + text, fontsize=8, ha='left', va='baseline', color=INK)


# ================================================================== (a) the Kirchhoff cone
axA = ax_in(0.02, 0.02, 2.02, 1.86)
axA.set_xlim(-2.95, 2.95); axA.set_ylim(-0.95, 4.80); axA.set_aspect('equal'); axA.axis('off')
title(0.04, 1.95, 'a', r'Signed weights live in a cone')
d = np.ones(3) / np.sqrt(3); e1 = np.array([1, -1, 0]) / np.sqrt(2); e2 = np.array([1, 1, -2]) / np.sqrt(6)
TH = np.deg2rad(38); KS = 2.25                          # view tilt; stretch of the cone axis (schematic)


def scr(p):
    p = np.atleast_2d(p)
    return np.stack([p @ e1, KS * (p @ d) * np.cos(TH) - (p @ e2) * np.sin(TH)], 1)


Rcap = np.sqrt(6); hcap = np.sqrt(3)
t = np.linspace(0, 2 * np.pi, 721)
rim3 = hcap * d[None] + Rcap * (np.cos(t)[:, None] * e1[None] + np.sin(t)[:, None] * e2[None])
rim = scr(rim3)
# tangent points of the silhouette from the apex (origin): cross(p, p') = 0 on the rim
dr = np.gradient(rim, axis=0)
cr = rim[:, 0] * dr[:, 1] - rim[:, 1] * dr[:, 0]
idx = np.nonzero(np.sign(cr[:-1]) != np.sign(cr[1:]))[0]
ta, tb = sorted(t[idx][:2])
# the front arc of the rim (the part below the silhouette tangency points, sin t > 0 is the front)
front = (t >= ta) & (t <= tb) if np.mean(np.sin(t[(t >= ta) & (t <= tb)])) > 0 else ~((t >= ta) & (t <= tb))
arc = rim[front]
if arc[0, 0] > arc[-1, 0]: arc = arc[::-1]
# shaded side surface: thin facets between generators, Lambert shading in screen space
light = np.array([-0.45, 0.35, 0.82]); light /= np.linalg.norm(light)
tf = t[front]
for k in range(len(tf) - 1):
    t0, t1 = tf[k], tf[k + 1]
    p0 = hcap * d + Rcap * (np.cos(t0) * e1 + np.sin(t0) * e2); p1 = hcap * d + Rcap * (np.cos(t1) * e1 + np.sin(t1) * e2)
    nrm = np.cross(p0, p1); nrm /= np.linalg.norm(nrm)
    if nrm @ (np.sin(TH) * d + np.cos(TH) * e2) < 0: nrm = -nrm
    s = 0.5 + 0.5 * max(0.0, nrm @ light)
    col = (1 - 0.20 * (1 - s)) * np.array([0.86, 0.91, 0.97])
    q = scr(np.stack([np.zeros(3), p0, p1]))
    axA.add_patch(Polygon(q, closed=True, facecolor=col, edgecolor=col, lw=0.3, zorder=1))
# silhouette lines
for tt in (ta, tb):
    p = scr(hcap * d + Rcap * (np.cos(tt) * e1 + np.sin(tt) * e2))[0]
    axA.plot([0, p[0]], [0, p[1]], color=K_EDGE, lw=0.8, zorder=2, solid_capstyle='round')
# the slice disk (top of the cone) and its rim
axA.add_patch(Polygon(rim, closed=True, facecolor=K_CAP, edgecolor='none', zorder=3))
axA.plot(rim[:, 0], rim[:, 1], color=K_EDGE, lw=0.9, zorder=4)
# the orthant: triangle on the disk and its edges on the surface (the hidden one dashed)
V3 = 3 * np.eye(3)
tri = scr(V3)
axA.add_patch(Polygon(tri, closed=True, facecolor=NN_FILL, edgecolor=NN_EDGE, lw=0.6, ls=(0, (2.5, 1.6)), zorder=4.5))
for k in range(3):
    p = scr(V3[k])[0]
    if (V3[k] - hcap * d) @ e2 < 0: continue          # the hidden edge (behind the cone) is not drawn
    axA.plot([0, p[0]], [0, p[1]], color=NN_EDGE, lw=0.6, zorder=2.5)
axA.plot(0, 0, marker='o', ms=2.2, color=K_EDGE, zorder=5)
axA.text(0.14, -0.05, r'$0$', fontsize=6.5, color=K_EDGE, ha='left', va='top')
# paths, centrally projected onto the slice w1 + w2 + w3 = 3
P = {mm: scr(3 * p / p.sum(1, keepdims=True)) for mm, p in paths.items()}
axA.plot(P['logadam'][:, 0], P['logadam'][:, 1], color=C_LOG, lw=1.0, zorder=6, solid_capstyle='round')
axA.plot(*P['logadam'][-1], marker='^', ms=3.6, mfc='white', mec=C_LOG, mew=0.9, zorder=7)
axA.plot(P['ohm'][:, 0], P['ohm'][:, 1], color=C_OHM, lw=1.3, zorder=6.5, solid_capstyle='round',
         solid_joinstyle='round')
axA.plot(P['adam'][:, 0], P['adam'][:, 1], color=C_ADAM, lw=1.2, ls=(0, (2.4, 1.3)), zorder=6.6)
xa = P['adam'][-1]
axA.plot(*xa, marker='x', color=FAILRED, ms=4.6, mew=1.25, zorder=8)
st = scr(3 * ws / ws.sum())[0]
axA.plot(*st, marker='*', color=NAVY, ms=8, mec='white', mew=0.5, zorder=9)
axA.plot(*P['ohm'][0], marker='o', ms=2.6, color=INK, zorder=9)
# labels
kw = dict(fontsize=7, zorder=10, path_effects=HALO)
axA.text(st[0] - 0.20, st[1] - 0.04, r'$w_\star$', color=NAVY, ha='right', va='center', **kw)
axA.text(xa[0] + 0.02, xa[1] - 0.17, 'leaves $\\mathcal{K}$', color=FAILRED, ha='center', va='top', fontsize=6.5,
         zorder=10, path_effects=HALO)
axA.text(0.0, 3.55, r'$w\geq0$', color='#5b6577', ha='center', va='center', fontsize=7, zorder=10)
axA.text(2.55, 3.95, r'$\mathcal{K}$', color=K_EDGE, ha='center', va='center', fontsize=9.5, zorder=10)
print('screen positions: start', P['ohm'][0].round(2), 'star', st.round(2), 'adam end', xa.round(2),
      'logadam end', P['logadam'][-1].round(2))

# legend of the three paths: one row at the bottom
lx, ly = -2.85, -0.70
for k, (lab_, col, ls_, lw_, wd_) in enumerate([('Adam', C_ADAM, (0, (2.4, 1.3)), 1.2, 1.55),
                                                ('log-Adam', C_LOG, '-', 1.0, 2.05), (r'Ohm', C_OHM, '-', 1.45, 1.4)]):
    axA.plot([lx, lx + 0.42], [ly, ly], color=col, lw=lw_, ls=ls_, solid_capstyle='round')
    axA.text(lx + 0.52, ly, lab_, color=INK, fontsize=6.5, va='center', ha='left')
    lx += wd_
# inset: the triangle graph with one negative edge (top right)
gx, gy, gr = -2.35, 4.35, 0.30
node = [(gx - gr, gy - 0.55 * gr), (gx + gr, gy - 0.55 * gr), (gx, gy + 0.62 * gr)]
for (i, j), wv in zip(E, ws):
    (x0, y0), (x1, y1) = node[i], node[j]
    if wv < 0: axA.plot([x0, x1], [y0, y1], color=FAILRED, lw=1.0, ls=(0, (2, 1.2)), zorder=11)
    else: axA.plot([x0, x1], [y0, y1], color=INK, lw=1.0, zorder=11)
for (x0, y0) in node:
    axA.add_patch(Circle((x0, y0), 0.075, facecolor='white', edgecolor=INK, lw=0.7, zorder=12))

# ================================================================== (b) one step of Ohm
title(2.13, 1.95, 'b', r'One step of Ohm')
axB = ax_in(2.10, 0.02, 3.06, 1.86)
axB.set_xlim(0, 3.06); axB.set_ylim(0, 1.86); axB.axis('off')
cw, ch, cy = 0.885, 1.30, 0.44                      # card width, height, bottom
cx = [0.13, 1.115, 2.10]
heads = ['Resistances', 'Adam in ohms', 'Trust region']
for k in range(3):
    fc, ec = CARD[k]
    axB.add_patch(FancyBboxPatch((cx[k], cy), cw, ch, boxstyle='round,pad=0,rounding_size=0.07', facecolor=fc,
                                 edgecolor=ec, lw=0.8, zorder=1))
    # numbered header
    axB.add_patch(Circle((cx[k] + 0.11, cy + ch - 0.11), 0.062, facecolor=ec, edgecolor='none', zorder=3))
    axB.text(cx[k] + 0.11, cy + ch - 0.112, str(k + 1), color='white', fontsize=6, ha='center', va='center',
             fontweight='bold', zorder=4)
    axB.text(cx[k] + 0.205, cy + ch - 0.112, heads[k], color=INK, fontsize=6.8, ha='left', va='center',
             fontweight='bold', zorder=4)
# arrows between the cards and in/out
akw = dict(arrowstyle='-|>,head_length=3.2,head_width=1.8', color=INK, lw=0.8, shrinkA=0, shrinkB=0)
for k in range(2):
    axB.add_patch(FancyArrowPatch((cx[k] + cw + 0.015, cy + ch / 2), (cx[k + 1] - 0.015, cy + ch / 2), **akw))
axB.add_patch(FancyArrowPatch((0.0, cy + ch / 2), (cx[0] - 0.012, cy + ch / 2), **akw))
axB.text(0.0, cy + ch / 2 + 0.06, r'$w_t$', fontsize=6.5, ha='left', va='bottom', color=INK)

# layout inside a card (heights above the card bottom cy): icon centre, two formula lines, a grey note
IC, F1, F2, NT = 0.80, 0.385, 0.27, 0.045
# --- card 1: a small graph, one edge e and its effective resistance
c0 = cx[0]; yb = cy + IC - 0.20
G = {0: (0.20, 0.27), 1: (0.44, 0.42), 2: (0.68, 0.27), 3: (0.60, 0.05), 4: (0.28, 0.05)}
GE = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3), (1, 4)]
for (i, j) in GE:
    (x0, y0), (x1, y1) = G[i], G[j]
    hl = (i, j) == (3, 4)
    axB.plot([c0 + x0, c0 + x1], [yb + y0, yb + y1], color=CARD[0][1] if hl else '#9aa6b8', lw=1.5 if hl else 0.7,
             zorder=3, solid_capstyle='round')
for k_, (x0, y0) in G.items():
    axB.add_patch(Circle((c0 + x0, yb + y0), 0.032, facecolor='white', edgecolor=INK, lw=0.6, zorder=4))
axB.text(c0 + 0.44, yb + 0.075, r'$e$', fontsize=6.5, color=CARD[0][1], ha='center', va='bottom', zorder=5)
# zigzag resistor below the edge, joined to its endpoints
z0, z1, yz = c0 + 0.28, c0 + 0.60, yb - 0.10
xs = np.linspace(z0 + 0.06, z1 - 0.06, 9); ys = yz + 0.026 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0])
axB.plot(np.r_[z0, xs, z1], np.r_[yz, ys, yz], color=INK, lw=0.65, zorder=4, solid_joinstyle='miter')
for zz in (z0, z1):
    axB.plot([zz, zz], [yz, yb + 0.05 - 0.032], color=INK, lw=0.5, ls=(0, (1, 1)), zorder=3)
axB.text(z1 + 0.04, yz, r'$R_e$', fontsize=6.5, ha='left', va='center', color=INK)
axB.text(c0 + cw / 2, cy + F1, r'$R_e=b_e^{\top}L(w_t)^{+}b_e$', fontsize=6.4, ha='center', va='center', color=INK)
axB.text(c0 + cw / 2, cy + F2, r'effective resistances', fontsize=6.0, ha='center', va='center', color=INK)
axB.text(c0 + cw / 2, cy + NT, 'one Cholesky of $L(w_t)$', fontsize=5.6, ha='center', va='bottom', color=GREY)

# --- card 2: gradient bars, divided by the resistances, then Adam
c1 = cx[1]; y0b = cy + IC - 0.02
gb = [0.06, -0.30, 0.18]; rb = [0.20, 0.95, 0.62]
def bars(x0, vals, col, y0=y0b, wd=0.05, gap=0.022):
    for k_, v in enumerate(vals):
        axB.add_patch(plt.Rectangle((x0 + k_ * (wd + gap), y0 if v >= 0 else y0 + v), wd, abs(v), facecolor=col,
                                    edgecolor='none', zorder=4))
    axB.plot([x0 - 0.02, x0 + 3 * wd + 2 * gap + 0.02], [y0, y0], color=INK, lw=0.5, zorder=5)
bars(c1 + 0.09, gb, '#9aa6b8')
gam = np.array(gb) / np.array(rb); gam = gam / np.abs(gam).max() * 0.17
bars(c1 + 0.585, gam, C_OHM)
axB.add_patch(FancyArrowPatch((c1 + 0.315, y0b), (c1 + 0.56, y0b), arrowstyle='-|>,head_length=2.4,head_width=1.4',
                              color=INK, lw=0.6, zorder=5))
axB.text(c1 + 0.437, y0b + 0.035, r'$\div R$', fontsize=6.2, ha='center', va='bottom', color=INK)
axB.text(c1 + 0.18, y0b + 0.21, r'$g_t$', fontsize=6.5, ha='center', va='bottom', color=GREY)
axB.text(c1 + 0.67, y0b + 0.21, r'$\gamma_t$', fontsize=6.5, ha='center', va='bottom', color=C_OHM)
axB.text(c1 + cw / 2, cy + F1, r'$u_t=\mathrm{Adam}(\gamma_t)$', fontsize=6.4, ha='center', va='center', color=INK)
axB.text(c1 + cw / 2, cy + F2, r'$x_t=u_t/R$', fontsize=6.4, ha='center', va='center', color=INK)
axB.text(c1 + cw / 2, cy + NT, 'unit-free on every edge', fontsize=5.6, ha='center', va='bottom', color=GREY)

# --- card 3: the trust region (a Kirchhoff ball) clips the step
c2 = cx[2]
ox, oy = c2 + 0.34, cy + IC - 0.04
axB.add_patch(Ellipse((ox, oy), 0.44, 0.26, angle=22, facecolor='white', edgecolor=CARD[2][1], lw=0.8, zorder=3))
tip = np.array([0.40, 0.16]); u = tip / np.linalg.norm(tip)
a_, b_, ang = 0.22, 0.13, np.deg2rad(22)
Rm = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
uu = Rm @ u; sb = 1 / np.sqrt((uu[0] / a_) ** 2 + (uu[1] / b_) ** 2)
axB.plot([ox + sb * u[0], ox + tip[0]], [oy + sb * u[1], oy + tip[1]], color=GREY, lw=0.7, ls=(0, (1.6, 1.2)), zorder=4)
axB.add_patch(FancyArrowPatch((ox, oy), (ox + sb * u[0], oy + sb * u[1]),
                              arrowstyle='-|>,head_length=2.6,head_width=1.5', color=CARD[2][1], lw=1.0, zorder=5,
                              shrinkA=0, shrinkB=0))
axB.plot(ox, oy, marker='o', ms=2.2, color=INK, zorder=6)
axB.text(ox - 0.03, oy - 0.03, r'$w_t$', fontsize=6.2, ha='right', va='top', color=INK)
axB.text(ox + tip[0] + 0.01, oy + tip[1] + 0.005, r'$x_t$', fontsize=6.2, ha='left', va='bottom', color=GREY)
axB.text(ox - 0.05, oy - 0.20, r'$\|x\|_{w_t}\leq\rho$', fontsize=5.8, ha='center', va='center', color=CARD[2][1])
axB.text(c2 + cw / 2, cy + F1, r'$w_{t+1}=w_t+c_t\,x_t$', fontsize=6.4, ha='center', va='center', color=INK)
axB.text(c2 + cw / 2, cy + F2, r'$c_t=\min(1,\rho/\|x_t\|_{w_t})$', fontsize=6.0, ha='center', va='center', color=INK)
axB.text(c2 + cw / 2, cy + NT, 'one product with $L(w_t)^{+}$', fontsize=5.6, ha='center', va='bottom', color=GREY)

# --- the guarantee below the cards
gx0, gw = 0.13, 2.855
axB.add_patch(FancyBboxPatch((gx0, 0.045), gw, 0.27, boxstyle='round,pad=0,rounding_size=0.06', facecolor='#f4f6f9',
                             edgecolor='#c4cbd6', lw=0.6, zorder=1))
axB.text(gx0 + gw / 2, 0.18, r'every step size:  $w_{t+1}\in\mathcal{K}$  and  '
         r'$(1-\rho)\,L(w_t)\preceq L(w_{t+1})\preceq(1+\rho)\,L(w_t)$', fontsize=6.6, ha='center', va='center',
         color=INK)
axB.add_patch(FancyArrowPatch((cx[2] + cw / 2, cy - 0.005), (cx[2] + cw / 2, 0.318),
                              arrowstyle='-|>,head_length=2.4,head_width=1.4', color=INK, lw=0.6, zorder=5))

# ================================================================== (c) eigenvalues of every step
title(5.27, 1.95, 'c', r'Every step is spectral')
axC = ax_in(5.55, 0.33, 1.13, 1.50)
T_SHOW = 14
ea, eo = EIG['adam'], EIG['ohm'][:T_SHOW]
axC.axhspan(1 - RHO, 1 + RHO, color='#e8f4ec', zorder=0, lw=0)
for yv in (1 - RHO, 1 + RHO):
    axC.axhline(yv, color=C_OHM, lw=0.6, ls=(0, (2.2, 1.4)), zorder=1)
axC.axhline(0, color=GREY, lw=0.6, zorder=1)
ts = np.arange(1, T_SHOW + 1)
axC.fill_between(ts, eo[:, 0], eo[:, 1], color=C_OHM, alpha=0.22, lw=0, zorder=2)
axC.plot(ts, eo[:, 0], color=C_OHM, lw=1.2, zorder=3); axC.plot(ts, eo[:, 1], color=C_OHM, lw=1.2, zorder=3)
ta_ = np.arange(1, len(ea) + 1)
for j in range(2):
    axC.plot(ta_, ea[:, j], color=C_ADAM, lw=1.0, ls=(0, (2.4, 1.3)), marker='v', ms=2.8, mfc='white', mew=0.7,
             zorder=4)
axC.plot(ta_[-1], ea[-1, 0], marker='x', color=FAILRED, ms=4.6, mew=1.25, ls='none', zorder=6)
axC.set_xlim(0.4, T_SHOW + 0.6); axC.set_ylim(-0.48, 1.62)
axC.set_xticks([1, 5, 10]); axC.set_yticks([0, 0.5, 1, 1.5]); axC.set_yticklabels(['0', '0.5', '1', '1.5'])
axC.tick_params(labelsize=6.2, length=2)
axC.set_xlabel('step $t$', fontsize=6.8, labelpad=1)
axC.set_ylabel(r'eig. of $L(w_t)^{+}L(w_{t+1})$', fontsize=6.8, labelpad=1.5)
axC.text(T_SHOW + 0.3, 1 + RHO + 0.04, r'$1+\rho$', fontsize=6, color=C_OHM, ha='right', va='bottom')
axC.text(T_SHOW + 0.3, 1 - RHO - 0.04, r'$1-\rho$', fontsize=6, color=C_OHM, ha='right', va='top')
axC.text(ta_[-1] + 0.75, ea[-1, 0] + 0.03, 'indefinite', fontsize=6, color=FAILRED, ha='left', va='center')
axC.text(10.5, 0.80, 'Ohm', fontsize=6.5, color=C_OHM, ha='center', va='top', fontweight='bold')
axC.text(6.0, 0.22, 'Adam', fontsize=6.5, color=C_ADAM, ha='center', va='center')

os.makedirs(style.OUT, exist_ok=True)
out = os.path.join(style.OUT, 'fig_overview')
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
print('saved', out)
