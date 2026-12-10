#!/usr/bin/env python3
"""Figure 1 of the VariogramAdam paper (one step of Algorithm 1), drawn in TikZ with the paper's own fonts (Times
text, Computer Modern math). Needs pdflatex with the standard packages fix-cm, standalone, times, amsmath, amssymb,
pifont, xcolor and tikz.

    python3 figures/fig_overview.py            # figures/output/fig1_overview.pdf and .png (KIRCH_FIGURES to move)
    python3 figures/fig_overview.py --readme   # also assets/variogramadam_update.png, the figure of the README

Layout (487.8 pt = the paper's text width, 152 pt tall): five cards for one step of Algorithm 1 (signed edge weights
-> effective resistances -> resistance frame -> Adam in the frame -> spectral trust region), the next-iteration
loop and one line of guarantees. Every tile, edge width, ellipse and arrow comes from the toy problem of
figures/overview_toy.py (hexagon plus inscribed triangle, one negative edge, three steps of Algorithm 1);
check_numbers() there asserts every claim the figure draws, and cross_check_repo() recomputes the numbers with the
package in src/variogramadam.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import overview_toy as B  # noqa: E402  (toy problem, Algorithm 1, slice geometry, checks)

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT_DIR = os.environ.get('KIRCH_FIGURES', os.path.join(HERE, 'output'))
OUT_PDF = os.path.join(OUT_DIR, 'fig1_overview.pdf')
OUT_PNG = os.path.join(OUT_DIR, 'fig1_overview.png')
README_PNG = os.path.join(ROOT, 'assets', 'variogramadam_update.png')

W, H = 487.8, 152.0                       # \textwidth of icml2027 x height (pt)

# ----------------------------------------------------------------------------------------------- palette
HEX = dict(ink='1F2933', grey='6B7280', lgrey='A3A9B4', rule='D5D9E0',
           blue='2F6DB5', purple='7652A8', orange='D27A2C', teal='1D8A88', green='2E8B57',
           red='D1495B', navy='1E3A5F', adam='D9779B')


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def mix(c1, c2, t):
    """(1-t) c1 + t c2 for colours given as hex strings or rgb arrays."""
    a = rgb(c1) if isinstance(c1, str) else c1
    b = rgb(c2) if isinstance(c2, str) else c2
    return (1 - t) * a + t * b


def hexof(c):
    c = np.clip(np.round(np.asarray(c) * 255), 0, 255).astype(int)
    return '%02X%02X%02X' % tuple(c)


COLORS = {}


def col(c):
    """Name of a TikZ colour for an rgb array or hex string (defined once in the preamble)."""
    h = c if isinstance(c, str) else hexof(c)
    name = 'c' + h
    COLORS[name] = h
    return name


def shade(val, vmax, hue, neg=HEX['lgrey'], gamma=0.65, lo=0.10, hi=0.90):
    """Cell colour: |val| / vmax on a white -> hue ramp (white -> grey ramp for negative entries)."""
    t = min(1.0, abs(val) / vmax) ** gamma if vmax > 0 else 0.0
    return mix('FFFFFF', hue if val >= 0 else neg, lo + (hi - lo) * t)


# ----------------------------------------------------------------------------------------------- TikZ writer
OUT = []


def Y(y):
    """Layout coordinates have y downwards from the top edge; TikZ has y upwards."""
    return H - y


def emit(s):
    OUT.append(s)


def fs(size, lead=None, sf=False, bf=False, it=False):
    f = r'\fontsize{%.2f}{%.2f}\selectfont' % (size, lead or size * 1.2)
    if sf:
        f += r'\sffamily'
    if bf:
        f += r'\bfseries'
    if it:
        f += r'\itshape'
    return f


def text(x, y, s, size, color='ink', anchor='base', sf=False, bf=False, it=False, extra=''):
    c = color if color in COLORS else col(HEX.get(color, color))
    emit(r'\node[inner sep=0pt, anchor=%s, text=%s, font=%s%s] at (%.2f,%.2f) {%s};'
         % (anchor, c, fs(size, sf=sf, bf=bf, it=it), extra, x, Y(y), s))


def rbox(x0, y0, x1, y1, r, fill=None, draw=None, lw=0.6, dash=None, opacity=None):
    opts = ['rounded corners=%.2fpt' % r, 'line width=%.2fpt' % lw]
    opts.append('fill=%s' % col(fill) if fill is not None else '')
    opts.append('draw=%s' % col(draw) if draw is not None else '')
    if dash:
        opts.append('dash pattern=%s' % dash)
    if opacity is not None:
        opts.append('fill opacity=%.2f' % opacity)
    opts = ', '.join(o for o in opts if o)
    emit(r'\path[%s] (%.2f,%.2f) rectangle (%.2f,%.2f);' % (opts, x0, Y(y0), x1, Y(y1)))


def line(pts, color, lw, dash=None, arrow=None, cap='round', join='round', extra=''):
    opts = ['draw=%s' % col(color), 'line width=%.2fpt' % lw, 'line cap=%s' % cap, 'line join=%s' % join]
    if dash:
        opts.append('dash pattern=%s' % dash)
    if arrow:
        opts.append(arrow)
    if extra:
        opts.append(extra)
    emit(r'\draw[%s] %s;' % (', '.join(opts), ' -- '.join('(%.2f,%.2f)' % (x, Y(y)) for x, y in pts)))


def arrow_tip(length=3.4, width=3.0, color=None):
    return '-{Stealth[length=%.2fpt, width=%.2fpt%s]}' % (length, width, '' if color is None else ', fill=' + col(color))


def poly(pts, fill=None, draw=None, lw=0.5, dash=None, closed=True, extra=''):
    opts = ['line width=%.2fpt' % lw, 'line join=round']
    if fill is not None:
        opts.append('fill=%s' % col(fill))
    if draw is not None:
        opts.append('draw=%s' % col(draw))
    if dash:
        opts.append('dash pattern=%s' % dash)
    if extra:
        opts.append(extra)
    path = ' -- '.join('(%.2f,%.2f)' % (x, Y(y)) for x, y in pts) + (' -- cycle' if closed else '')
    emit(r'\path[%s] %s;' % (', '.join(opts), path))


def circle(x, y, r, fill=None, draw=None, lw=0.6):
    opts = ['line width=%.2fpt' % lw]
    if fill is not None:
        opts.append('fill=%s' % col(fill))
    if draw is not None:
        opts.append('draw=%s' % col(draw))
    emit(r'\path[%s] (%.2f,%.2f) circle (%.2fpt);' % (', '.join(opts), x, Y(y), r))


# ----------------------------------------------------------------------------------------------- glyphs
CELL_W, CELL_H = 7.0, 4.55                 # one entry of an m-vector
MAT_C = 5.45                               # one entry of an n x n matrix


def vector(x, y, vals, hue, signed=True, mark=None, vmax=None):
    """Column vector with top-left corner (x, y); returns its bottom y."""
    vmax = vmax or max(abs(v) for v in vals)
    n = len(vals)
    h = n * CELL_H
    edge = mix(hue, '000000', 0.10)
    emit(r'\begin{scope}')
    emit(r'\clip[rounded corners=1.1pt] (%.2f,%.2f) rectangle (%.2f,%.2f);' % (x, Y(y), x + CELL_W, Y(y + h)))
    for i, v in enumerate(vals):
        c = shade(v, vmax, hue) if signed or v >= 0 else shade(abs(v), vmax, hue)
        emit(r'\fill[%s] (%.2f,%.2f) rectangle (%.2f,%.2f);'
             % (col(c), x, Y(y + i * CELL_H), x + CELL_W, Y(y + (i + 1) * CELL_H)))
    for i in range(1, n):
        line([(x, y + i * CELL_H), (x + CELL_W, y + i * CELL_H)], 'FFFFFF', 0.35, cap='butt')
    emit(r'\end{scope}')
    rbox(x, y, x + CELL_W, y + h, 1.1, draw=edge, lw=0.55)
    if mark is not None:
        rbox(x - 0.25, y + mark * CELL_H - 0.25, x + CELL_W + 0.25, y + (mark + 1) * CELL_H + 0.25, 0.6,
             draw=HEX['red'], lw=0.75)
    return y + h


def matrix(x, y, A, pos_hue, neg_hue, gamma=0.65):
    n = A.shape[0]
    vmax = np.abs(A).max()
    s = n * MAT_C
    emit(r'\begin{scope}')
    emit(r'\clip[rounded corners=1.2pt] (%.2f,%.2f) rectangle (%.2f,%.2f);' % (x, Y(y), x + s, Y(y + s)))
    for i in range(n):
        for j in range(n):
            v = A[i, j]
            c = shade(v, vmax, pos_hue, neg=neg_hue, gamma=gamma)
            emit(r'\fill[%s] (%.2f,%.2f) rectangle (%.2f,%.2f);'
                 % (col(c), x + j * MAT_C, Y(y + i * MAT_C), x + (j + 1) * MAT_C, Y(y + (i + 1) * MAT_C)))
    for k in range(1, n):
        line([(x + k * MAT_C, y), (x + k * MAT_C, y + s)], 'FFFFFF', 0.35, cap='butt')
        line([(x, y + k * MAT_C), (x + s, y + k * MAT_C)], 'FFFFFF', 0.35, cap='butt')
    emit(r'\end{scope}')
    rbox(x, y, x + s, y + s, 1.2, draw=mix(pos_hue, '000000', 0.10), lw=0.55)
    return y + s


# ----------------------------------------------------------------------------------------------- layout
GAP = 8.0
WIDTHS = [88.0, 98.0, 76.0, 91.0]
WIDTHS.append(W - 2 * 1.0 - 4 * GAP - sum(WIDTHS))
CARD_TOP, CARD_H = 1.2, 113.4
HUES = ['blue', 'purple', 'orange', 'teal', 'green']
TITLES = ['Signed edge weights', 'Effective resistances', 'Resistance frame', 'Adam in the frame',
          'Spectral trust region']
SUBS = [r'in the Kirchhoff cone $\mathcal{K}$', 'one Cholesky factorization', 'frame gradient',
        'moments in frame units', r'a Dikin ellipsoid inside $\mathcal{K}$']
LAB_Y = 32.4                               # baseline of glyph labels (from the card top)
GLYPH_Y = 35.8                             # top of the vectors
DIM_Y = 83.0                               # baseline of the size labels
BOX_Y0, BOX_Y1 = 86.6, 110.2               # formula box
FS_TITLE, FS_SUB, FS_LAB, FS_DIM, FS_EQ = 8.2, 6.7, 7.3, 6.3, 7.0


def card_x():
    xs, x = [], 1.0
    for w in WIDTHS:
        xs.append(x)
        x += w + GAP
    return xs


def card(i, x):
    w, hue = WIDTHS[i], HEX[HUES[i]]
    y0, y1 = CARD_TOP, CARD_TOP + CARD_H
    rbox(x, y0, x + w, y1, 5.0, fill=mix('FFFFFF', hue, 0.055), draw=mix('FFFFFF', hue, 0.85), lw=0.8)
    # stage number and title, then the subtitle
    text(x + 4.6, y0 + 11.6, r'\ding{%d}' % (182 + i), FS_TITLE + 0.3, color=hue, anchor='base west')
    text(x + 14.0, y0 + 11.6, TITLES[i], FS_TITLE, color=hexof(mix(hue, '000000', 0.15)), anchor='base west',
         bf=True)
    text(x + 14.0, y0 + 20.3, SUBS[i], FS_SUB, color='grey', anchor='base west')
    # formula box
    rbox(x + 4.0, y0 + BOX_Y0, x + w - 4.0, y0 + BOX_Y1, 3.0, fill='FFFFFF', draw=mix('FFFFFF', hue, 0.45), lw=0.5)


def formula(x, i, l1, l2):
    w = WIDTHS[i]
    cxm = x + w / 2
    text(cxm, CARD_TOP + BOX_Y0 + 9.3, l1, FS_EQ, sf=False)
    text(cxm, CARD_TOP + BOX_Y0 + 19.3, l2, FS_EQ, sf=False)


def lab(x, s, color='ink', y=None):
    text(x, CARD_TOP + (y or LAB_Y), s, FS_LAB, color=color, sf=False)


def dim(x, s):
    text(x, CARD_TOP + DIM_Y, s, FS_DIM, color='grey', sf=False)


def between(x0, x1, y, sym, size=8.5):
    text((x0 + x1) / 2, y, sym, size, color='grey', anchor='center', sf=False)


def hand_arrow(x0, x1, y, color, lw=0.8, label=None, label_color=None):
    line([(x0, y), (x1, y)], color, lw, arrow=arrow_tip(3.0, 2.8, color), cap='butt')
    if label:
        text((x0 + x1) / 2, y - 2.2, label, 6.4, color=label_color or color, anchor='base', sf=False)


# ----------------------------------------------------------------------------------------------- the cards
def draw_card1(x, D):
    S = D['S']
    w = S['w']
    hue = HEX['blue']
    # graph: hexagon 0..5 (node k at angle 90 - 60 k degrees) plus the triangle (0,2),(2,4),(4,0)
    cx, cy, r = x + 22.5, CARD_TOP + GLYPH_Y + 20.7, 16.0
    P = [(cx + r * np.cos(np.deg2rad(90 - 60 * k)), cy - r * np.sin(np.deg2rad(90 - 60 * k))) for k in range(6)]
    wpos = np.abs(w[np.arange(B.M) != B.NEG]).max()
    for k, (a, b) in enumerate(B.EDGES):
        if k == B.NEG:
            continue
        line([P[a], P[b]], mix('FFFFFF', hue, 0.95), 0.55 + 1.55 * w[k] / wpos, cap='round')
    a, b = B.EDGES[B.NEG]
    line([P[a], P[b]], HEX['red'], 1.0, dash='on 1.9pt off 1.3pt', cap='butt')
    for (px, py) in P:
        circle(px, py, 2.55, fill='FFFFFF', draw=HEX['ink'], lw=0.6)
    mx = (P[a][0] + P[b][0]) / 2
    text(mx + 3.2, (P[a][1] + P[b][1]) / 2, r'$e^-$', 7.0, color='red', anchor='west', sf=False)
    lab(cx, r'$w_t\in\mathcal{K}$')
    # Laplacian
    mxl = x + 50.4
    Lm = B.lap(w)
    yb = matrix(mxl, CARD_TOP + GLYPH_Y + 3.9, Lm, hue, HEX['lgrey'])   # grey = negative entries, as in every card
    lab(mxl + 3 * MAT_C, r'$L_t=L(w_t)$')
    dim(mxl + 3 * MAT_C, r'$n\times n$')
    formula(x, 0, r'$L(w)=\sum_e w_e\,b_eb_e^{\top}$', r'$\mathcal{K}:\ L(w)\succ0$ on $\mathcal{U}^{\perp}$')


def draw_card2(x, D):
    S = D['S']
    hue = HEX['purple']
    mx0 = x + 11.0
    Lp = S['Lp']
    matrix(mx0, CARD_TOP + GLYPH_Y + 3.9, Lp, hue, HEX['lgrey'])
    lab(mx0 + 3 * MAT_C, r'$L_t^{+}$')
    dim(mx0 + 3 * MAT_C, r'$n\times n$')
    vx = x + 67.5
    hand_arrow(mx0 + 6 * MAT_C + 3.0, vx - 3.2, CARD_TOP + GLYPH_Y + 20.6, hue)
    vector(vx, CARD_TOP + GLYPH_Y, S['R'], hue, mark=B.NEG)
    lab(vx + CELL_W / 2, r'$R_t$')
    dim(vx + CELL_W / 2, r'$m$')
    text(vx + CELL_W + 2.0, CARD_TOP + GLYPH_Y + (B.NEG + 0.5) * CELL_H, r'$e^-$', 6.6, color='red',
         anchor='west', sf=False)
    formula(x, 1, r'$L_t^{+}=(L_t+P_{\mathcal{U}})^{-1}-P_{\mathcal{U}}$', r'$R_{t,e}=b_e^{\top}L_t^{+}b_e$')


def draw_card3(x, D):
    S = D['S']
    hue = HEX['orange']
    step = 22.0
    x0 = x + (WIDTHS[2] - (2 * step + CELL_W)) / 2
    ys = CARD_TOP + GLYPH_Y
    vector(x0, ys, S['g'], hue)
    vector(x0 + step, ys, S['R'], HEX['purple'])
    vector(x0 + 2 * step, ys, S['gam'], hue)
    for k, s_ in enumerate([r'$g_t$', r'$R_t$', r'$\gamma_t$']):
        lab(x0 + k * step + CELL_W / 2, s_)
        dim(x0 + k * step + CELL_W / 2, r'$m$')
    mid = ys + 4.5 * CELL_H
    between(x0 + CELL_W, x0 + step, mid, r'$\div$')
    between(x0 + step + CELL_W, x0 + 2 * step, mid, r'$=$')
    formula(x, 2, r'$\gamma_t=g_t/R_t$', r'$g_t=\nabla f(w_t)$')


def draw_card4(x, D):
    S = D['S']
    hue, gre = HEX['teal'], HEX['green']
    ys = CARD_TOP + GLYPH_Y
    x0 = x + 9.0
    # Adam state m_t, v_t in a light box with the carry-over arrow
    rbox(x0 - 3.4, ys - 11.5, x0 + 2 * CELL_W + 5.0 + 3.4, ys + 9 * CELL_H + 3.0, 2.6,
         fill=mix('FFFFFF', hue, 0.10), draw=mix('FFFFFF', hue, 0.40), lw=0.45, dash='on 1.2pt off 0.9pt')
    vector(x0, ys, S['m'], hue)
    vector(x0 + CELL_W + 5.0, ys, S['v'], hue, signed=False)
    lab(x0 + CELL_W / 2, r'$m_t$')
    lab(x0 + 1.5 * CELL_W + 5.0, r'$v_t$')
    xu = x0 + 2 * CELL_W + 5.0 + 3.4 + 12.0
    hand_arrow(x0 + 2 * CELL_W + 5.0 + 3.4 + 1.6, xu - 1.8, ys + 4.5 * CELL_H, hue)
    vector(xu, ys, S['u'], hue)
    lab(xu + CELL_W / 2, r'$u_t$')
    xx = xu + CELL_W + 22.0
    hand_arrow(xu + CELL_W + 2.0, xx - 2.0, ys + 4.5 * CELL_H, gre, label=r'$\div R_t$', label_color='green')
    vector(xx, ys, S['x'], gre)
    lab(xx + CELL_W / 2, r'$x_t$')
    for xc in (x0 + CELL_W / 2, x0 + 1.5 * CELL_W + 5.0, xu + CELL_W / 2, xx + CELL_W / 2):
        dim(xc, r'$m$')
    formula(x, 3, r'$u_t=-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$', r'$x_t=u_t/R_t$')


# ---- card 5: the genuine slice of K through w_t that contains both steps
def contour_polys(X, Y_, Z, level, filled):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    if filled:
        cs = ax.contourf(X, Y_, Z, levels=[level, Z.max() + 1.0])
    else:
        cs = ax.contour(X, Y_, Z, levels=[level])
    out = []
    paths = cs.get_paths() if hasattr(cs, 'get_paths') else [p_ for c_ in cs.collections for p_ in c_.get_paths()]
    for path in paths:
        for poly_ in path.to_polygons(closed_only=False):
            if len(poly_) > 2:
                out.append(np.asarray(poly_))
    plt.close(fig)
    return out


def draw_card5(x, D):
    S = D['S']
    hue = HEX['green']
    SL = B.slice_data(S)
    rot = B.chart_rotation()
    pts = {k: rot @ v for k, v in SL['pts'].items()}
    ev, V = np.linalg.eigh(SL['Hab'])
    tt = np.linspace(0, 2 * np.pi, 241)
    ell = rot @ (V @ (np.vstack([np.cos(tt), np.sin(tt)]) * (B.RHO / np.sqrt(ev))[:, None]))
    Ach = np.c_[SL['a'], SL['b']] @ rot.T
    gneg = Ach[B.NEG]
    foot = -S['w'][B.NEG] / (gneg @ gneg) * gneg        # nearest point of the line w_{e-} = 0
    # panel rectangle (pt); window (chart units): the ellipse, both steps and a strip of {w >= 0} at the left
    px0, py0 = x + 5.0, CARD_TOP + 24.8
    pw, ph = WIDTHS[4] - 10.0, 58.6
    nf = foot / np.linalg.norm(foot)
    q = np.vstack([np.zeros(2), ell.T, pts['x'], pts['dE'], foot + SLICE_PAD['left'] * nf])
    lo = q.min(0) - np.array([0.0, SLICE_PAD['bottom']])
    hi = q.max(0) + np.array([SLICE_PAD['right'], SLICE_PAD['top']])
    k = min(pw / (hi[0] - lo[0]), ph / (hi[1] - lo[1]))            # pt per chart unit
    c = 0.5 * (lo + hi)
    xlim = (c[0] - pw / 2 / k, c[0] + pw / 2 / k)
    ylim = (c[1] - ph / 2 / k, c[1] + ph / 2 / k)
    Xg, Yg, lam, Wmin, Warg = B.slice_grid(S, SL, xlim, ylim, rot, res=301)
    nn = Wmin > 0
    assert nn.sum() > 50 and (lam[nn] > 0).all()                    # {w > 0} lies inside K
    assert (Warg[np.abs(Wmin) < 0.03] == B.NEG).all()               # its edge here is w_{e-} = 0 alone
    assert (lam > 0).any() and (lam < 0).any()

    def T(p):                                                       # chart -> layout pt
        return (px0 + (p[0] - xlim[0]) * k, py0 + (ylim[1] - p[1]) * k)

    emit(r'\begin{scope}')
    emit(r'\clip[rounded corners=2.6pt] (%.2f,%.2f) rectangle (%.2f,%.2f);' % (px0, Y(py0), px0 + pw, Y(py0 + ph)))
    rbox(px0, py0, px0 + pw, py0 + ph, 2.6, fill='FFFFFF')
    kfill = mix('FFFFFF', HEX['blue'], 0.10)
    for P_ in contour_polys(Xg, Yg, lam, 0.0, True):
        poly([T(p) for p in P_], fill=kfill, lw=0.0)
    grey = []
    for P_ in contour_polys(Xg, Yg, Wmin, 0.0, True):
        grey.append(np.array([T(p) for p in P_]))
        poly(grey[-1], fill=mix('FFFFFF', HEX['grey'], 0.17), lw=0.0)
    for P_ in contour_polys(Xg, Yg, Wmin, 0.0, False):
        line([T(p) for p in P_], mix(HEX['grey'], 'FFFFFF', 0.15), 0.6, dash='on 1.8pt off 1.2pt')
    for P_ in contour_polys(Xg, Yg, lam, 0.0, False):
        line([T(p) for p in P_], HEX['navy'], 1.0)
    # Dikin ellipse {||x||_{w_t} <= rho}
    poly([T(p) for p in ell.T], fill=mix('FFFFFF', hue, 0.16), draw=hue, lw=0.75, dash='on 2.2pt off 1.2pt')
    # Adam on the raw weights: one straight step that ends outside K
    o = T(np.zeros(2))
    dE = T(pts['dE'])
    line([o, dE], HEX['adam'], 1.1, cap='butt')
    xs_ = 2.3
    line([(dE[0] - xs_, dE[1] - xs_), (dE[0] + xs_, dE[1] + xs_)], HEX['red'], 1.15, cap='round')
    line([(dE[0] - xs_, dE[1] + xs_), (dE[0] + xs_, dE[1] - xs_)], HEX['red'], 1.15, cap='round')
    # VariogramAdam: capped step (solid arrow on the ellipse) and the rest of the uncapped x_t (dotted)
    st, xt = T(pts['step']), T(pts['x'])
    line([st, xt], hue, 0.7, dash='on 0.7pt off 1.1pt')
    circle(xt[0], xt[1], 1.15, fill='FFFFFF', draw=hue, lw=0.55)
    line([o, st], hue, 1.25, arrow=arrow_tip(3.4, 3.0, hue), cap='butt')
    circle(o[0], o[1], 1.45, fill=HEX['ink'])
    emit(r'\end{scope}')
    rbox(px0, py0, px0 + pw, py0 + ph, 2.6, draw=mix('FFFFFF', hue, 0.45), lw=0.5)
    dl = np.array([-gneg[1], gneg[0]])                                # direction of the line w_{e-} = 0
    F5 = dict(T=T, pts=pts, o=o, st=st, xt=xt, dE=dE, foot=T(foot), px0=px0, py0=py0, pw=pw, ph=ph, k=k, grey=grey,
              line_angle=np.degrees(np.arctan2(dl[1], dl[0])),
              xlim=xlim, ylim=ylim, lam=lam, Wmin=Wmin, Xg=Xg, Yg=Yg)
    formula(x, 4, r'$c_t=\min\bigl(1,\rho/\|x_t\|_{w_t}\bigr)$', r'$w_{t+1}=w_t+c_t\,x_t$')
    return F5


def label_card5(F5, offsets):
    """Labels of the slice; offsets in pt (points) or in fractions of the panel (regions)."""
    o, st, xt, dE = F5['o'], F5['st'], F5['xt'], F5['dE']
    dx, dy = offsets['w_t']
    text(o[0] + dx, o[1] + dy, r'$w_t$', 7.2, color='ink', anchor='center')
    dx, dy = offsets['cx']
    text((o[0] + st[0]) / 2 + dx, (o[1] + st[1]) / 2 + dy, r'$c_tx_t$', 6.8, color='green', anchor='center')
    dx, dy = offsets['x_t']
    text(xt[0] + dx, xt[1] + dy, r'$x_t$', 6.8, color='green', anchor='center')
    dx, dy = offsets['adam']
    text(dE[0] + dx, dE[1] + dy, 'Adam', 6.6, color='red', anchor='center')
    # w >= 0: inside the grey corner, along its dashed edge (the edge is the line w_{e-} = 0)
    g = max(F5['grey'], key=len)
    cxg, cyg = g.mean(0)
    ang = F5['line_angle']
    ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
    fx, fy = offsets['nn']
    emit(r'\node[inner sep=0pt, anchor=center, rotate=%.2f, text=%s, font=%s] at (%.2f,%.2f) {$w\geq0$};'
         % (ang, col(HEX['grey']), fs(6.4), cxg + fx, Y(cyg + fy)))
    for key, s_, size, colr in [('K', r'$\mathcal{K}$', 7.8, 'navy'), ('dK', r'$\partial\mathcal{K}$', 7.0, 'navy')]:
        fx, fy = offsets[key]
        text(F5['px0'] + fx * F5['pw'], F5['py0'] + fy * F5['ph'], s_, size, color=colr, anchor='center')


# ----------------------------------------------------------------------------------------------- frame
def connectors(xs):
    y = CARD_TOP + GLYPH_Y + 20.6
    for i in range(4):
        x0 = xs[i] + WIDTHS[i] + 1.4
        x1 = xs[i + 1] - 1.4
        line([(x0, y), (x1, y)], HEX['ink'], 0.85, arrow=arrow_tip(3.3, 3.0, HEX['ink']), cap='butt')


def loop(xs):
    y = CARD_TOP + CARD_H
    yl = y + 7.4
    xa = xs[4] + WIDTHS[4] * 0.5
    xb = xs[0] + WIDTHS[0] * 0.5
    c = mix(HEX['grey'], 'FFFFFF', 0.05)
    emit(r'\draw[draw=%s, line width=0.75pt, rounded corners=3.5pt, %s] (%.2f,%.2f) -- (%.2f,%.2f) -- (%.2f,%.2f) '
         r'-- (%.2f,%.2f);' % (col(c), arrow_tip(3.1, 2.8, c), xa, Y(y + 0.2), xa, Y(yl), xb, Y(yl), xb, Y(y + 0.9)))
    xm = (xa + xb) / 2
    emit(r'\node[fill=white, inner xsep=3pt, inner ysep=1.2pt, text=%s, font=%s] at (%.2f,%.2f) '
         r'{next iteration: \ $w_t\leftarrow w_{t+1}$};' % (col(HEX['grey']), fs(6.8, it=False), xm, Y(yl)))


def guarantees():
    y0, y1 = 130.4, 150.0
    gre = HEX['green']
    rbox(1.0, y0, W - 1.0, y1, 4.0, fill=mix('FFFFFF', gre, 0.07), draw=mix('FFFFFF', gre, 0.55), lw=0.55)
    items = [r'$w_t\in\mathcal{K}$ for every step size',
             r'$(1-\rho)L_t\preceq L_{t+1}\preceq(1+\rho)L_t$',
             r'on forests: Adam on $\log w$',
             r"stationarity at Adam's rate"]
    tick = r'{\color{%s}\ding{51}}\,' % col(gre)
    body = (r'{\color{%s}\bfseries Guarantees}\hspace{12pt}' % col(mix(gre, '000000', 0.15))
            + r'\hspace{12pt}'.join(tick + s for s in items))
    emit(r'\node[inner sep=0pt, anchor=center, text=%s, font=%s] at (%.2f,%.2f) {%s};'
         % (col(HEX['ink']), fs(7.6), W / 2, Y((y0 + y1) / 2 - 0.3), body))


# ----------------------------------------------------------------------------------------------- build
SLICE_ROT = 91.0                           # chart orientation: VariogramAdam's step points up, Adam's up-right
SLICE_PAD = dict(left=0.38, right=0.22, bottom=0.06, top=0.32)
LABELS5 = dict(w_t=(0.0, 5.8), cx=(-7.6, 0.0), x_t=(5.0, 0.0), adam=(0.0, -6.0),
               K=(0.90, 0.84), dK=(0.92, 0.44), nn=(-1.9, -0.9))


def build(readme=False, repo_check=True):
    D = B.compute()
    B.check_numbers(D, verbose=False)
    if repo_check:
        B.cross_check_repo(D)
    B.SLICE_ROT = SLICE_ROT
    OUT.clear()
    xs = card_x()
    for i, x in enumerate(xs):
        card(i, x)
    draw_card1(xs[0], D)
    draw_card2(xs[1], D)
    draw_card3(xs[2], D)
    draw_card4(xs[3], D)
    F5 = draw_card5(xs[4], D)
    label_card5(F5, LABELS5)
    connectors(xs)
    loop(xs)
    guarantees()
    defs = '\n'.join(r'\definecolor{%s}{HTML}{%s}' % (k, v) for k, v in sorted(COLORS.items()))
    tex = (r'''\RequirePackage{fix-cm}
\documentclass[border=0pt]{standalone}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{pifont}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
''' + defs + r'''
\begin{document}
\begin{tikzpicture}[x=1pt, y=1pt]
\useasboundingbox (0,0) rectangle (%.2f,%.2f);
''' % (W, H) + '\n'.join(OUT) + r'''
\end{tikzpicture}
\end{document}
''')
    if shutil.which('pdflatex') is None:
        print('fig_overview.py: pdflatex not found, figure skipped')
        return None
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        with open(os.path.join(work, 'fig1.tex'), 'w') as f:
            f.write(tex)
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'fig1.tex'], cwd=work,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit('pdflatex failed')
        shutil.copy(os.path.join(work, 'fig1.pdf'), OUT_PDF)
    print('wrote', OUT_PDF)
    try:
        import fitz  # PyMuPDF, only for the PNG copies
    except ImportError:
        print('PyMuPDF not installed: no PNG written')
        return F5
    page = fitz.open(OUT_PDF)[0]
    page.get_pixmap(dpi=300, alpha=False).save(OUT_PNG)
    print('wrote', OUT_PNG)
    if readme:
        pad = 6.0                                                   # white margin in pt
        clip = fitz.Rect(-pad, -pad, page.rect.width + pad, page.rect.height + pad)
        page.get_pixmap(dpi=420, clip=clip, alpha=False).save(README_PNG)
        print('wrote', README_PNG)
    return F5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--readme', action='store_true', help='also write assets/variogramadam_update.png')
    ap.add_argument('--no-repo', action='store_true', help='skip the cross-check against src/variogramadam')
    args = ap.parse_args()
    build(readme=args.readme, repo_check=not args.no_repo)


if __name__ == '__main__':
    main()
