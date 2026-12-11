"""Figure 1 (label fig:overview): overview of Ohm, a vector illustration typeset by LaTeX/TikZ (fig_overview.tex).

(a) Signed weights of image patches: the sign pattern of the median fitted weights by pixel offset (Figure 4a): pixels
    that share a side attract, diagonal neighbours and pixels two apart repel.
(b) The Kirchhoff cone of a triangle graph, cut by the plane w1 + w2 + w3 = 1: the disk circumscribed about the simplex
    (the nonnegative weights). Paths (central projection onto the plane) from w0 = (0.3, 1.4, 1.3) for the likelihood
    of the planted model w* = (1.2, 1.0, -0.4), which has a negative edge: the first step of Adam, which is sign
    descent; the gradient is positive at w0, so the step lowers every weight by the step size ETA_ADAM, which exceeds
    the room 1/R_e(w0) of edge 1 (Proposition 4.3), and leaves the cone along the ray from the centre through w0; and
    the gradient flows of Adam on log-weights (it stops on the face w3 = 0, at the best weights of that face) and of
    Ohm, the frame gradient flow dw/dt = -grad f / R^2 (it reaches w*). Ellipses: trust regions {w + x : ||x||_w <= r} at points of Ohm's path, drawn at r = DIKIN_R for legibility.
(c) One step of Ohm (Algorithm 1) in three stages, and its guarantee.

This script computes the geometry of (b), writes it next to a copy of fig_overview.tex in a temporary folder and
compiles it with pdflatex (Times text and Computer Modern math, the fonts of the paper), so that all text is selectable
vector text. It needs pdflatex with TikZ; the PNG copy for the README needs PyMuPDF (skipped without it).

    python figures/fig_overview.py          # writes figures/output/fig_overview.{pdf,png}"""
import os
import shutil
import subprocess
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('KIRCH_FIGURES', os.path.join(HERE, 'output'))   # as in style.py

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
W0 = np.array([0.3, 1.4, 1.3])
ETA_ADAM = 0.99         # step size of Adam's first step (sign descent); the room of edge 1 at w0 is 0.974
DIKIN_R = 0.3           # drawn radius of the trust regions


def grad(w):
    """Gradient of the likelihood f(w) = <w, R(w*)> - log T(w) of the planted model."""
    return resist(W_STAR) - resist(w)


def adam_step():
    """The first step of Adam, w0 - eta * sign(grad f(w0)) (Adam's first step is sign descent)."""
    assert (grad(W0) > 0).all() and ETA_ADAM >= 1 / resist(W0).max()
    return np.array([W0, W0 - ETA_ADAM * np.sign(grad(W0))])


def log_flow(h=0.02, n=60000):
    """Gradient flow of Adam on log-weights, d(log w)/dt = -w * grad f (explicit Euler)."""
    th, path = np.log(W0), [W0.copy()]
    for _ in range(n):
        w = np.exp(th)
        th = th - h * w * grad(w)
        path.append(np.exp(th))
    return np.array(path)


def ohm_flow(h=0.02, n=20000, cap=0.02):
    """Frame gradient flow of Ohm, dw/dt = -grad f / R^2, with every Euler step capped at Kirchhoff length `cap`."""
    w, path = W0.copy(), [W0.copy()]
    for _ in range(n):
        x = -h * grad(w) / resist(w) ** 2
        x = x * min(1.0, cap / np.sqrt(x @ metric(w) @ x))
        w = w + x
        path.append(w.copy())
        if np.abs(w - W_STAR).max() < 1e-6:
            break
    return np.array(path)


def proj(W):
    """Central projection onto the plane w1 + w2 + w3 = 1, in orthonormal coordinates of that plane: the centroid
    of the simplex at the origin, the vertex e3 at the bottom."""
    W = np.atleast_2d(W)
    S = W / W.sum(1, keepdims=True)
    return np.c_[(S[:, 0] - S[:, 1]) / np.sqrt(2), (S[:, 0] + S[:, 1] - 2 * S[:, 2]) / np.sqrt(6)]


Q = np.linalg.qr(np.c_[np.ones(3), np.eye(3)[:, :2]])[0][:, 1:]    # orthonormal basis of {x : sum(x) = 0}


def dikin(w, r=DIKIN_R, k=48):
    """Boundary of the trust region {w + x : sum(x) = 0, ||x||_w <= r}, projected (an ellipse)."""
    ev, V = np.linalg.eigh(Q.T @ metric(w) @ Q)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    A = r * (V @ (np.vstack([np.cos(th), np.sin(th)]) / np.sqrt(ev)[:, None]))
    return proj(w[None, :] + (Q @ A).T)


def thin(q, step):
    """Subsample a polyline: keep a point once it is at least `step` from the last kept one, and the end point."""
    keep = [q[0]]
    for p in q[1:-1]:
        if np.linalg.norm(p - keep[-1]) >= step:
            keep.append(p)
    if len(keep) > 1 and np.linalg.norm(q[-1] - keep[-1]) < step / 2:
        keep.pop()
    keep.append(q[-1])
    return np.array(keep)


def rim_crossing(a, b, R):
    """Point where the segment a -> b (a inside, b outside the circle of radius R) crosses the circle."""
    d = b - a
    A, Bq, C = d @ d, 2 * a @ d, a @ a - R * R
    s = (-Bq + np.sqrt(Bq * Bq - 4 * A * C)) / (2 * A)
    return a + s * d


def coords(q, scale):
    return ' '.join(f'({x * scale:.3f},{y * scale:.3f})' for x, y in q)


def main():
    P = {'adam': adam_step(), 'log': log_flow(), 'ohm': ohm_flow()}
    assert not inside(P['adam'][-1]) and all(inside(w) for w in P['adam'][:-1])
    assert all(inside(w) for w in P['ohm']) and all(inside(w) for w in P['log'])
    assert np.abs(P['ohm'][-1] - W_STAR).max() < 1e-3 * np.abs(W_STAR).max()
    face = np.array([1 / resist(W_STAR)[0], 1 / resist(W_STAR)[1], 0.0])     # best weights on the face w3 = 0
    assert P['log'][-1][2] < 1e-2 and np.abs(P['log'][-1][:2] - face[:2]).max() < 1e-2, (P['log'][-1], face)

    R = np.sqrt(2 / 3)               # radius of the disk (the cut of the cone)
    SC = 2.05 / R                    # cm per unit of the plane: the disk has radius 2.05 cm
    qa, ql, qo = proj(P['adam']), proj(P['log']), proj(P['ohm'])
    ql, qo = thin(ql, 0.012), thin(qo, 0.012)
    exit_pt = rim_crossing(qa[-2], qa[-1], R)
    V = proj(np.eye(3))              # vertices of the simplex (on the circle)

    # trust regions at points of Ohm's path, chosen by arc length
    full = proj(P['ohm'])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
    picks = [int(np.searchsorted(arc, f * arc[-1])) for f in (0.0, 0.36, 0.7)] + [len(full) - 1]
    ell = [dikin(P['ohm'][i]) for i in picks]

    lines = [
        '% generated by fig_overview.py: geometry of panel (b), in cm',
        f'\\def\\diskR{{{R * SC:.3f}}}',
        f'\\def\\simplex{{{coords(V, SC)}}}',
        f'\\def\\adamExit{{{coords([exit_pt], SC)}}}',
        f'\\def\\adamOut{{{coords([exit_pt + 0.2 * (qa[-1] - qa[0]) / np.linalg.norm(qa[-1] - qa[0])], SC)}}}',
        f'\\def\\pathLog{{{coords(ql, SC)}}}',
        f'\\def\\logEnd{{{coords([ql[-1]], SC)}}}',
        f'\\def\\pathOhm{{{coords(qo, SC)}}}',
        f'\\def\\wzero{{{coords([qo[0]], SC)}}}',
        f'\\def\\wstar{{{coords(proj(W_STAR), SC)}}}',
    ]
    for k, (i, e) in enumerate(zip(picks, ell)):
        lines.append(f'\\def\\dikin{"ABCD"[k]}{{{coords(e, SC)}}}')
        lines.append(f'\\def\\dikinC{"ABCD"[k]}{{{coords([full[i]], SC)}}}')
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, 'fig_overview_data.tex'), 'w').write('\n'.join(lines) + '\n')
        shutil.copy(os.path.join(HERE, 'fig_overview.tex'), tmp)
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'fig_overview.tex'],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit('pdflatex failed')
        shutil.copy(os.path.join(tmp, 'fig_overview.pdf'), os.path.join(OUT, 'fig_overview.pdf'))
    try:                             # PNG copy for the README (assets/ohm_overview.png)
        import fitz
        fitz.open(os.path.join(OUT, 'fig_overview.pdf'))[0].get_pixmap(dpi=300).save(os.path.join(OUT, 'fig_overview.png'))
    except ImportError:
        print('PyMuPDF not installed: no PNG copy')
    print('wrote', os.path.join(OUT, 'fig_overview.pdf') + '; Adam leaves the cone in one step from', np.round(qa[0], 3),
          '; log-Adam ends at', np.round(P['log'][-1], 4), 'best on the face', np.round(face, 4),
          '; Ohm flow steps', len(P['ohm']), '; trust regions at', picks)


if __name__ == '__main__':
    main()
