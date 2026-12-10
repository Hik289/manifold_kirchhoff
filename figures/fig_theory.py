"""Figure 2 (Section 4, label fig:theory).
(a) The Kirchhoff cone of a triangle with Dikin ellipses and the paths of Adam, Adam on log-weights and VariogramAdam,
all with step size 0.3, toward a planted model with one negative edge weight. The paths are the true trajectories of
run() (every iterate, centrally projected onto the slice w1+w2+w3 = 3): VariogramAdam swings twice across the
direction of the planted model (Adam's momentum) before it settles. Markers sit on every 10th iterate, except where,
walking back from the end of the path, a marker would overlap a later one or the star of the planted model: log-Adam
ends in one marker where it stalls, VariogramAdam in the star.
(b) Iterations of gradient descent with the optimal constant step on barbell graphs in three coordinate systems.
(c) Iterations of sign descent against the dynamic range of the planted weights on a path.
In (b) and (c) markers are measurements (results/mechanism.json, written by mechanism.py) and lines are theory: (b) the
iterations predicted by the condition numbers of the barbell proposition (label prop:main-barbell), (c) the two
bounds of the dynamic-range theorem (label thm:main-range). The figure never names a theorem number (the caption
cites the results). Prints the facts of (a) and the measured against the predicted counts of (b)."""
import os, json, math
import numpy as np, networkx as nx, matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.text as mtext
import matplotlib.patheffects as pe
import style, mechanism
from style import COLOR, SHORT, MARK, FULL, NAVY, FAILRED, GREY, panel_label, line_kw, marker_kw
import runstore as RS
style.setup()
HERE = os.path.dirname(os.path.abspath(__file__))
MD = RS.load(os.path.join(RS.DATA, 'mechanism.json'))
FS = 7                                      # direct labels, as legends
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]   # grid lines do not run through labels (as Figure 3)
ADAM_LS = (0, (2.6, 1.5))                   # Adam on raw weights is dashed, as in Figure 3
K_FILL, NN_FILL = '#eaf2fb', '#d8e0ea'      # inside K, and the orthant w >= 0 inside it (as in Figure 1)
EVERY = 10                                  # (a): a marker on every 10th iterate of the paths
STAR_MS, STAR_CLEAR = 8.5, 0.6              # (a): star size (pt); clearance (pt) of a path marker from the star and from
                                            # the other markers of its path


def tint(c, a):
    """colour c mixed with white; a = share of c (theory lines are drawn in a lighter tint than the measurements)"""
    return tuple(1 - a * (1 - np.array(mcolors.to_rgb(c))))


THEORY_TINT = 0.5

# ---------------- (a) triangle K3: cone {e1>0, e2>0}; slice w1+w2+w3=3 is the disk |w-1|^2 < 6
E = [(0, 1), (1, 2), (0, 2)]; n = 3; m = 3
B = np.zeros((m, n))
for k, (i, j) in enumerate(E): B[k, i] = 1; B[k, j] = -1
J = np.ones((n, n)) / n
lap = lambda w: B.T @ np.diag(w) @ B
green = lambda w: np.linalg.inv(lap(w) + J) - J
inside = lambda w: np.linalg.eigvalsh(lap(w) + J)[0] > 1e-12
Rv = lambda w: np.einsum('ij,jk,ik->i', B, green(w), B)
Hm = lambda w: (lambda P: P * P)(B @ green(w) @ B.T)
ws = np.array([2.0, 1.4, -0.65]); Rs = Rv(ws)          # planted weights, one negative edge
grad = lambda w: Rs - Rv(w)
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
            th = th - eta * (mo / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-12); w = np.exp(th); path.append(w.copy())
        else:
            r = Rv(w); gam = g / r; mo = .9 * mo + .1 * gam; v = .999 * v + .001 * gam * gam
            x = -eta * (mo / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-12) / r
            ln = np.sqrt(x @ Hm(w) @ x); x = x * min(1, 0.5 / ln); w = w + x; path.append(w.copy())
    return np.array(path)
e1 = np.array([1, -1, 0]) / np.sqrt(2); e2 = np.array([1, 1, -2]) / np.sqrt(6); c0 = np.ones(3)
proj = lambda w: (lambda u: np.array([(u - c0) @ e1, (u - c0) @ e2]))(3 * w / w.sum())
LR = 0.3                                                 # the same step size for the three methods
paths = {mm: run(mm, LR) for mm in ['adam', 'logadam', 'kadam_d']}
out = [not inside(w) for w in paths['adam']]
assert out[-1] and not any(out[:-1])                    # raw Adam stops at its first iterate outside K
assert all(inside(w) for w in paths['kadam_d']) and all(inside(w) for w in paths['logadam'])
assert all(w.sum() > 0 for p in paths.values() for w in p)     # the central projection onto the slice is defined
err = {mm: np.linalg.norm(paths[mm][-1] - ws) for mm in paths}
print(f"(a) Adam left K at step {len(out) - 1} (Kirchhoff polynomial w1w2+w2w3+w1w3 = "
      f"{(lambda w: w[0] * w[1] + w[1] * w[2] + w[0] * w[2])(paths['adam'][-1]):.4f}); "
      f"log-Adam after {len(paths['logadam']) - 1} steps: w = {np.round(paths['logadam'][-1], 4)}, "
      f"error ||w - w*|| = {err['logadam']:.3f}; VariogramAdam after {len(paths['kadam_d']) - 1} steps: "
      f"w = {np.round(paths['kadam_d'][-1], 4)}, error {err['kadam_d']:.2e} (||w*|| = {np.linalg.norm(ws):.3f})")

# (a) spans both rows; (b) and (c) sit in the top row and their tick and axis labels fill the bottom row
fig = plt.figure(figsize=(FULL, 1.8))
gs = fig.add_gridspec(2, 3, width_ratios=[2.33, 1.75, 1.75], height_ratios=[1, 0.35], wspace=0.24, hspace=0)
axs = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
LABELS = {0: [], 1: [], 2: []}                 # direct labels of each panel, checked against its lines and markers


def lab(ax, text, xy, xytext, color, ha='right', va='center'):
    """Direct label at xytext with a thin leader line to xy (data coordinates)."""
    t = ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=FS, ha=ha, va=va, zorder=9,
                    arrowprops=dict(arrowstyle='-', lw=0.45, color=color, shrinkA=1.5, shrinkB=1.5))
    LABELS[axs.index(ax)].append(t)
    return t


def txt(ax, x, y, text, color, **kw):
    """Direct label without a leader line."""
    t = ax.text(x, y, text, color=color, fontsize=kw.pop('fontsize', FS), **kw)
    LABELS[axs.index(ax)].append(t)
    return t


ax = axs[0]
R0 = np.sqrt(6); th_ = np.linspace(0, 2 * np.pi, 400)
ax.fill(R0 * np.cos(th_), R0 * np.sin(th_), color=K_FILL, lw=0, zorder=0)
ax.plot(R0 * np.cos(th_), R0 * np.sin(th_), color=NAVY, lw=0.9, zorder=2)
tri = np.array([proj(np.array(v, float)) for v in [(3, 1e-9, 1e-9), (1e-9, 3, 1e-9), (1e-9, 1e-9, 3), (3, 1e-9, 1e-9)]])
ax.fill(tri[:, 0], tri[:, 1], color=NN_FILL, lw=0, zorder=1)
ax.plot(tri[:, 0], tri[:, 1], color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=2)
U = np.stack([e1, e2], 1)
ell = {}
for p in [(1, 1, 1), (-0.3, 1.55, 1.75), (1.55, -0.3, 1.75), (0.35, 2.45, 0.2)]:
    w = np.array(p, float); w = 3 * w / w.sum()
    ev, V = np.linalg.eigh(U.T @ Hm(w) @ U)
    a = np.linspace(0, 2 * np.pi, 160)
    z = V @ (0.5 * np.stack([np.cos(a), np.sin(a)]) / np.sqrt(ev)[:, None])
    pts = np.array([proj(w + U @ zz) for zz in z.T]); ell[p] = pts
    ax.plot(pts[:, 0], pts[:, 1], color='#8a8a8a', lw=0.55, zorder=3)
P = {mm: np.array([proj(w) for w in paths[mm]]) for mm in paths}
ts = proj(ws)
# the three paths, told apart by line and marker as well as colour: Adam on log-weights thin with hollow triangles
# (ending in one where it stalls, on the edge w3 = 0 of the orthant), VariogramAdam thick with filled dots (ending in
# the star), Adam on raw weights dashed on top (as in Figure 3), ending in the failure cross at its first iterate
# outside K (as in Figure 1). The markers (every EVERY-th iterate, thinned by path_markers once the layout is final)
# are separate artists above all three paths, so that no path runs through a marker. Lines and markers as in Figure 3.
PATH = {}                                                  # the marker artists of the two paths
for mm in ['logadam', 'kadam_d']:
    kw = line_kw(mm, label=False); kw.update(solid_joinstyle='round', solid_capstyle='round')
    ax.plot(P[mm][:, 0], P[mm][:, 1], **kw)                # the path
    kw = marker_kw(mm); kw.update(ls='none', markevery=slice(EVERY, None, EVERY), zorder=7 if mm == 'logadam' else 7.1)
    PATH[mm], = ax.plot(P[mm][:, 0], P[mm][:, 1], **kw)    # its markers
kw = line_kw('adam', label=False); kw.update(ls=ADAM_LS, zorder=6.5)
ax.plot(P['adam'][:, 0], P['adam'][:, 1], **kw)
xa = P['adam'][-1]                                       # first iterate of raw Adam outside K
ax.plot(*xa, marker='x', color=FAILRED, ms=5, mew=1.3, ls='none', zorder=8)
STAR, = ax.plot(*ts, marker='*', color=NAVY, ms=STAR_MS, mec='white', mew=0.5, ls='none', zorder=8.5)
ax.plot(0, 0, marker='o', color=GREY, ms=2.8, mew=0, ls='none', zorder=8)            # common start w0 = 1
txt(ax, -0.17, 0.0, '$w_0$', GREY, ha='right', va='center')
txt(ax, xa[0] + 0.27, xa[1], SHORT['adam'] + r', left $\mathcal{K}$', COLOR['adam'], ha='left', va='center')
lab(ax, r'planted $w_\star$', ts, (-0.4, 2.76), NAVY)
ka = P['kadam_d'][np.argmax(P['kadam_d'][:, 0])]          # tip of the first swing of VariogramAdam
lab(ax, SHORT['kadam_d'], ka, (2.05, 1.86), COLOR['kadam_d'], ha='left')
lab(ax, SHORT['logadam'], P['logadam'][EVERY], (2.62, 0.42), COLOR['logadam'], ha='left')


def path_markers(line, end=None):
    """Iterates of a path that carry a marker: every EVERY-th one, walking back from the last, except where its marker
    would come within STAR_CLEAR pt of a marker already kept or of the glyph `end` that ends the path (the star).
    Without `end` the last iterate keeps its marker, so that the path ends in one. Needs the final layout (distances in
    points)."""
    px = fig.dpi / 72
    xy = line.get_transform().transform(np.column_stack(line.get_data()))
    rad = lambda ln: (ln.get_markersize() + ln.get_markeredgewidth()) / 2          # marker radius (pt)
    taken = [] if end is None else [(end.get_transform().transform(np.column_stack(end.get_data()))[0], rad(end))]
    keep = []
    for t in range((len(xy) - 1) // EVERY * EVERY, 0, -EVERY):
        if all(np.hypot(*(xy[t] - c)) > (r + rad(line) + STAR_CLEAR) * px for c, r in taken):
            keep.append(t); taken.append((xy[t], rad(line)))
    return keep[::-1]
lab(ax, '$\\partial\\mathcal{K}$: $L(w)$\nsingular', R0 * np.array([np.cos(-0.85), np.sin(-0.85)]), (2.2, -2.05),
    NAVY, ha='left')
txt(ax, 0, -1.25, r'$w\geq0$', GREY, ha='center', va='center')
DIKIN_AT = np.array([-2.25, -2.0])               # the leader ends at the point of the ellipse nearest to the label
lab(ax, 'Dikin\nellipses', min(ell[(-0.3, 1.55, 1.75)], key=lambda q: np.hypot(*(q - DIKIN_AT))), DIKIN_AT, GREY)
ax.set_xlim(-3.36, 4.42); ax.set_ylim(-2.52, 2.97); ax.set_aspect('equal', adjustable='box', anchor='W')
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ['left', 'bottom']: ax.spines[s].set_visible(False)
panel_label(ax, 'a', 'Kirchhoff cone of a triangle')

# ---------------- (b) barbells. Markers: iterations of gradient descent with the optimal constant step
# 2/(lambda_min + lambda_max) until the suboptimality is at most eps |f*|, eps = 1e-10 (mechanism.barbell_iterations).
# Lines: the iterations predicted by the condition numbers kappa = k^2/2, k, 1 of the barbell proposition. On a
# quadratic with condition number kappa this step shrinks the suboptimality by at least ((kappa-1)/(kappa+1))^2 per
# iteration, so from the initial suboptimality D0 of the measured run it needs
#     N(kappa) = ceil(log(D0 / (eps |f*|)) / (2 log((kappa+1)/(kappa-1)))),    N(1) = 1.
EPS_B, DELTA_B = mechanism.barbell_iterations.__defaults__[:2]


def start_suboptimality(k):
    """D0 = f(w0) - f* and |f*| of the barbell run of mechanism.barbell_iterations: the same graph, objective and
    start (its random generator 3); only the setup is evaluated, no descent is run."""
    G = nx.convert_node_labels_to_integers(nx.barbell_graph(k, 0)); Bk = mechanism.incidence(G); mk, nk = Bk.shape
    Jk = np.ones((nk, nk)) / nk; w1 = np.ones(mk)
    Rk = np.einsum('ij,jk,ik->i', Bk, np.linalg.inv(Bk.T @ Bk + Jk) - Jk, Bk)
    f = lambda w: w @ Rk - np.linalg.slogdet(Bk.T @ (w[:, None] * Bk) + Jk)[1]
    z = np.random.default_rng(3).standard_normal(mk); w0 = w1 * np.exp(DELTA_B * z / np.abs(z).max())
    return f(w0) - f(w1), abs(f(w1))


def predicted(kappa, d0, fs):
    if kappa < 1 + 1e-9:
        return 1
    return math.ceil(math.log(d0 / (EPS_B * fs)) / (2 * math.log((kappa + 1) / (kappa - 1))))


ax = axs[1]
ks = np.array(sorted(int(k) for k in MD['barbell']), float)
coords = [('log', 'logadam', lambda k: k ** 2 / 2), ('frame', 'kadam_d', lambda k: k),
          ('kirchhoff', 'ours_ng', lambda k: np.ones_like(k))]
D0 = {int(k): start_suboptimality(int(k)) for k in ks}
it, pred = {}, {}
for c, mm, kap in coords:
    kd = np.array([MD['barbell'][str(int(k))][c]['kappa'] for k in ks])
    assert np.allclose(kd, kap(ks), rtol=1e-8)                    # the condition numbers of the proposition
    it[c] = np.array([MD['barbell'][str(int(k))][c]['iterations'] for k in ks], float)
    pred[c] = np.array([predicted(q, *D0[int(k)]) for q, k in zip(kd, ks)], float)
    kw = line_kw(mm, label=False); kw['color'] = tint(COLOR[mm], THEORY_TINT); kw['zorder'] = 2
    ax.plot(ks, pred[c], solid_joinstyle='round', solid_capstyle='round', dash_capstyle='round', **kw)   # theory
    kw = marker_kw(mm); kw['ls'] = 'none'
    ax.plot(ks, it[c], **kw)                                                       # measurements
    print(f"(b) {c}: measured {it[c].astype(int).tolist()}, predicted {pred[c].astype(int).tolist()}, "
          f"measured/predicted {np.round(it[c] / pred[c], 3).tolist()}")
for c in ['log', 'frame']:                       # the start is reproduced: counts within 10% below the prediction
    assert np.all(it[c] <= pred[c]) and np.all(it[c] >= 0.9 * pred[c])
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels(['4', '8', '16', '32']); ax.minorticks_off()
YLO, YHI = 0.2, 7000                             # room below the kappa = 1 line for its label
ax.set_xlim(3.5, 37); ax.set_ylim(YLO, YHI)
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(['1', '10', '100', '1000'])
txt(ax, 3.85, 2600, r'log-weights, $\kappa=k^2/2$', COLOR['logadam'], ha='left', va='center', path_effects=HALO)
txt(ax, 35, 15.5, r'resistance frame, $\kappa=k$', COLOR['kadam_d'], ha='right', va='center', path_effects=HALO)
txt(ax, 3.85, math.sqrt(YLO), r'Kirchhoff metric, $\kappa=1$', COLOR['ours_ng'], ha='left', va='center',
    path_effects=HALO)                           # centred between the line at 1 and the bottom of the axes
ax.set_xlabel(r'clique size $k$'); ax.set_ylabel('iterations')
panel_label(ax, 'b', 'Gradient descent on barbells')

# ---------------- (c) dynamic range on a path: raw and frame sign descent to relative accuracy 5% on every edge
ax = axs[2]
rs = sorted(int(r) for r in MD['range']); eps = 0.05
raw = [MD['range'][str(r)]['raw'] for r in rs]; frm = [MD['range'][str(r)]['frame'] for r in rs]
rr = np.geomspace(rs[0], rs[-1], 400)
lo = lambda r: ((1 - eps) * r - 1) / (2 * eps)                   # dynamic-range theorem, raw weights: lower bound
hi = lambda r: np.ceil((1 + 2 * eps) * np.log(r) / eps)          # dynamic-range theorem, resistance frame: upper bound
assert all(y >= lo(r) for r, y in zip(rs, raw)) and all(y <= hi(r) for r, y in zip(rs, frm))
for mm, f_ in [('adam', lo), ('kadam_d', hi)]:
    kw = line_kw(mm, label=False); kw['color'] = tint(COLOR[mm], THEORY_TINT); kw['zorder'] = 2
    ax.plot(rr, f_(rr), solid_capstyle='round', **kw)                              # theory
for mm, y in [('adam', raw), ('kadam_d', frm)]:
    kw = marker_kw(mm); kw['ls'] = 'none'
    ax.plot(rs, y, **kw)                                                           # measurements
ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off()
ax.set_xlim(6, 1.7e6); ax.set_ylim(6, 6e7)
ax.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5, 1e6]); ax.set_xticklabels(['$10^1$', '', '$10^3$', '', '$10^5$', ''])
ax.set_yticks([1e1, 1e3, 1e5, 1e7]); ax.set_yticklabels(['$10^1$', '$10^3$', '$10^5$', '$10^7$'])
txt(ax, 3e3, 3e5, 'raw weights', COLOR['adam'], ha='right', va='center', path_effects=HALO)
x0 = 3.2e3; y0 = lo(x0) / 4.2                    # below the line, parallel to it (slope 1 in log-log)
txt(ax, x0, y0, 'lower bound', COLOR['adam'], ha='center', va='center', rotation=np.degrees(np.arctan2(y0, x0)),
    transform_rotates_text=True, rotation_mode='anchor', path_effects=HALO)
txt(ax, 1.3e6, 600, 'upper bound', COLOR['kadam_d'], ha='right', va='bottom', path_effects=HALO)
txt(ax, 1.3e6, 22, 'resistance frame', COLOR['kadam_d'], ha='right', va='center', path_effects=HALO)
ax.set_xlabel(r'dynamic range $w_{\max}/w_{\min}$'); ax.set_ylabel('iterations')
panel_label(ax, 'c', 'Sign descent on a path')
for a in axs[1:]:                                # every line and marker inside the axes (margin: check_margins)
    for ln in a.lines:
        x_, y_ = (np.asarray(v, float) for v in ln.get_data())
        assert np.all((x_ > a.get_xlim()[0]) & (x_ < a.get_xlim()[1]) & (y_ > a.get_ylim()[0]) &
                      (y_ < a.get_ylim()[1])), ln


def check_margins(fig, pad_pt=2.0):
    """Every marker of (b) and (c) keeps pad_pt between its edge and the frame of its axes."""
    px = fig.dpi / 72
    for a in axs[1:]:
        bb = a.get_window_extent()
        for ln in a.lines:
            if ln.get_marker() in (None, 'None', 'none', '', ' '):
                continue
            xy = ln.get_transform().transform(np.column_stack([np.asarray(v, float) for v in ln.get_data()]))
            room = np.min([xy[:, 0] - bb.x0, bb.x1 - xy[:, 0], xy[:, 1] - bb.y0, bb.y1 - xy[:, 1]]) / px
            room -= (ln.get_markersize() + ln.get_markeredgewidth()) / 2
            print(f"    marker margin {'abc'[axs.index(a)]} {ln.get_marker()!s:2s} {room:5.2f} pt")
            assert room >= pad_pt, (a, ln, room)


def check_labels(fig, pad_pt=0.8):
    """Every direct label keeps pad_pt of free space to every line and marker of its panel (leader lines are not
    lines of the axes) and to every other label. Rotated labels are tested in their own frame; the box of an annotated
    label is that of its text alone (Annotation.get_window_extent would include the leader line)."""
    r = fig.canvas.get_renderer(); px = fig.dpi / 72
    worst = {}
    boxes = []
    for i, texts in LABELS.items():
        ax = axs[i]
        for t in texts:
            rot = t.get_rotation()
            t.set_rotation(0); bb = mtext.Text.get_window_extent(t, r); t.set_rotation(rot)
            if rot == 0:
                boxes.append((t.get_text(), bb))
            anchor = np.array(t.get_transform().transform(t.get_unitless_position()))
            c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
            to_frame = lambda q: (q - anchor) @ np.array([[c, -s], [s, c]]) + anchor   # undo the rotation
            gap = np.inf
            for ln in ax.lines:
                xy = ln.get_transform().transform(np.column_stack([np.asarray(v, float) for v in ln.get_data()]))
                if ln.get_linestyle() not in ('None', 'none', '', ' '):
                    seg = [a_ + np.linspace(0, 1, max(2, int(np.hypot(*(b_ - a_)) / (0.3 * px)) + 1))[:, None]
                           * (b_ - a_) for a_, b_ in zip(xy[:-1], xy[1:])]
                    q = to_frame(np.concatenate(seg))
                    d = np.hypot(np.maximum(0, np.maximum(bb.x0 - q[:, 0], q[:, 0] - bb.x1)),
                                 np.maximum(0, np.maximum(bb.y0 - q[:, 1], q[:, 1] - bb.y1))).min()
                    gap = min(gap, d / px - ln.get_linewidth() / 2)
                if ln.get_marker() not in (None, 'None', 'none', '', ' '):
                    me = ln.get_markevery()
                    q = to_frame(xy[me] if isinstance(me, (slice, list)) else xy)
                    d = np.hypot(np.maximum(0, np.maximum(bb.x0 - q[:, 0], q[:, 0] - bb.x1)),
                                 np.maximum(0, np.maximum(bb.y0 - q[:, 1], q[:, 1] - bb.y1))).min()
                    gap = min(gap, d / px - ln.get_markersize() / 2)
            worst[(i, t.get_text())] = gap
    for (i, s), g in worst.items():
        print(f"    label {'abc'[i]} {s!r:44s} free space {g:5.2f} pt")
    bad = {k: g for k, g in worst.items() if g < pad_pt}
    assert not bad, bad
    titles = [(a.title.get_text(), a.title.get_window_extent(r)) for a in axs]
    for k, (s1, b1) in enumerate(boxes):                 # labels touch neither each other nor a panel title
        for s2, b2 in boxes[k + 1:] + titles:
            assert not b1.padded(pad_pt * px / 2).overlaps(b2.padded(pad_pt * px / 2)), (s1, s2)


# lay out once, then size the bottom row to the decorations of (b) and (c) so that they end at the figure bottom
fig.align_xlabels(axs[1:])                       # the same baseline for 'clique size' and 'dynamic range'
style.save(fig, 'fig_theory')
rnd = fig.canvas.get_renderer(); H = fig.get_size_inches()[1]
dec = max(a.get_window_extent(rnd).y0 - a.get_tightbbox(rnd).y0 for a in axs[1:]) / fig.dpi
G = (fig.subplotpars.top - fig.subplotpars.bottom) * H
gs.set_height_ratios([G - dec, dec])
style.save(fig, 'fig_theory')
for mm, end in [('kadam_d', STAR), ('logadam', None)]:         # the layout is final: thin out the path markers
    PATH[mm].set_markevery(path_markers(PATH[mm], end))
assert PATH['logadam'].get_markevery()[-1] == len(P['logadam']) - 1      # log-Adam ends in a marker where it stalls
style.save(fig, 'fig_theory')
for mm in PATH:
    print(f"(a) {mm} markers on iterates {PATH[mm].get_markevery()}")
check_labels(fig)
check_margins(fig)
print('saved; panel (a) limits', np.round(axs[0].get_xlim(), 2), np.round(axs[0].get_ylim(), 2))
