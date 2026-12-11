"""Figure 2 (Section 4, label fig:theory), one column wide.
(a) Iterations of gradient descent with the optimal constant step on barbell graphs in three coordinate systems.
(b) Iterations of sign descent against the dynamic range of the planted weights on a path.
Markers are measurements (results/mechanism.json, written by mechanism.py) and lines are theory: (a) the iterations
predicted by the condition numbers of the barbell proposition (label prop:main-barbell), (b) the two bounds of the
dynamic-range theorem (label thm:main-range). The Kirchhoff cone of a triangle, panel (a) of the earlier version of this
figure, is now panel (a) of Figure 1 (fig_overview.py)."""
import os, json, math
import numpy as np, networkx as nx, matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import style, mechanism
import runstore as RS
from style import COLOR, SHORT, MARK, COL, NAVY, FAILRED, GREY, panel_label, line_kw, marker_kw
style.setup()
HERE = os.path.dirname(os.path.abspath(__file__))
MD = RS.load(os.path.join(RS.DATA, 'mechanism.json'))
FS = 6.5
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]


def tint(c, a):
    """colour c mixed with white; a = share of c (theory lines are drawn in a lighter tint than the measurements)"""
    return tuple(1 - a * (1 - np.array(mcolors.to_rgb(c))))


THEORY_TINT = 0.5
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.42), gridspec_kw=dict(wspace=0.42))


def txt(ax, x, y, text, color, **kw):
    return ax.text(x, y, text, color=color, fontsize=kw.pop('fontsize', FS), **kw)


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


ax = axs[0]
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
txt(ax, 3.85, 2600, r'log, $\kappa=k^2/2$', COLOR['logadam'], ha='left', va='center', path_effects=HALO)
txt(ax, 35, 13.5, r'frame, $\kappa=k$', COLOR['kadam_d'], ha='right', va='center', path_effects=HALO)
txt(ax, 3.85, math.sqrt(YLO), r'metric, $\kappa=1$', COLOR['ours_ng'], ha='left', va='center',
    path_effects=HALO)                           # centred between the line at 1 and the bottom of the axes
ax.set_xlabel(r'clique size $k$'); ax.set_ylabel('iterations')
panel_label(ax, 'a', 'Barbells')

# ---------------- (c) dynamic range on a path: raw and frame sign descent to relative accuracy 5% on every edge
ax = axs[1]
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
ax.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5, 1e6]); ax.set_xticklabels(['$10^1$', '', '', '$10^4$', '', ''])
ax.set_yticks([1e1, 1e3, 1e5, 1e7]); ax.set_yticklabels(['$10^1$', '$10^3$', '$10^5$', '$10^7$'])
txt(ax, 2.5e3, 6e5, 'raw', COLOR['adam'], ha='right', va='center', path_effects=HALO)
x0 = 3.2e3; y0 = lo(x0) / 4.2                    # below the line, parallel to it (slope 1 in log-log)
txt(ax, x0, y0, 'lower bound', COLOR['adam'], ha='center', va='center', rotation=np.degrees(np.arctan2(y0, x0)),
    transform_rotates_text=True, rotation_mode='anchor', path_effects=HALO)
txt(ax, 1.3e6, 600, 'upper bound', COLOR['kadam_d'], ha='right', va='bottom', path_effects=HALO)
txt(ax, 1.3e6, 22, 'frame', COLOR['kadam_d'], ha='right', va='center', path_effects=HALO)
ax.set_xlabel(r'$w_{\max}/w_{\min}$'); ax.set_ylabel('iterations')
panel_label(ax, 'b', 'Dynamic range')
for a in axs:                                # every line and marker inside the axes (margin: check_margins)
    for ln in a.lines:
        x_, y_ = (np.asarray(v, float) for v in ln.get_data())
        assert np.all((x_ > a.get_xlim()[0]) & (x_ < a.get_xlim()[1]) & (y_ > a.get_ylim()[0]) &
                      (y_ < a.get_ylim()[1])), ln



for a in axs:
    a.tick_params(labelsize=6.2)
    a.xaxis.label.set_size(7); a.yaxis.label.set_size(7)
fig.align_xlabels(axs)
style.save(fig, 'fig_theory')
