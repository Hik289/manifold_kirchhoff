"""Graphs and teacher conductances of the teacher-recovery experiments (used by run_teacher.py and by the numerical
checks in figures/mechanism.py).

Graphs
    ieee57, ieee118, ieee300   IEEE test systems from the MATPOWER case files <data_root>/matpower/case*.m: in-service
                               branches, parallel lines merged, susceptances 1/x
    lesmis, karate, florentine networkx: Les Miserables co-occurrences, Zachary's karate club, Florentine families
    grid<k>                    k x k grid
    knn<k>                     k-nearest-neighbour graph of 300 fixed random points in the unit square
    complete<k>                complete graph K_k
    barbell<k>                 two K_k joined by a bridge
    rgg<k>                     largest component of a random geometric graph on k points
    minnesota                  largest component of the edge list <data_root>/minnesota_edges.txt

Teachers
    real      the MATPOWER susceptances, scaled to median one
    pos<d>    log10 w uniform on [-d/2, d/2] (d decades)
    sgm<d>    pos<d>, then an eighth of the edges of leverage below 1/2 set, one at a time, to -0.3 times their
              single-edge stability limit 1/R_e(G - e), keeping only changes that stay in the cone ("signed")
    sgn<d>    the same at -0.6 times the limit (teachers near the stability boundary)

The paper's sixteen problems are ieee57/real, ieee118/real and pos4, sgm4 on ieee300, lesmis, karate, grid20, knn10,
complete30 and barbell15. Every random number comes from one generator seeded with SEED and used in a fixed order
(graph, then teacher), so every run of a problem sees the same graph and the same teacher.
"""
import math
import os

import numpy as np
import torch

from common import data_root

SEED = 20261207


def build_graph(name, rng, root=None):
    """(n, src, dst, real_w) of the graph `name`; real_w holds the line susceptances of the IEEE cases and NaN
    elsewhere. rng: the numpy Generator of the problem (used by the random graphs)."""
    import networkx as nx
    if name.startswith('grid'):
        k = int(name[4:]); G = nx.grid_2d_graph(k, k)
    elif name == 'karate':
        G = nx.karate_club_graph()
    elif name == 'lesmis':
        G = nx.les_miserables_graph()
    elif name == 'florentine':
        G = nx.florentine_families_graph()
    elif name.startswith('rgg'):
        k = int(name[3:]); r = math.sqrt(2.2 * math.log(k) / (math.pi * k))
        pos = {i: tuple(rng.random(2)) for i in range(k)}
        G = nx.random_geometric_graph(k, r, pos=pos)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    elif name.startswith('ieee'):
        path = os.path.join(data_root(root), 'matpower', f'case{name[4:]}.m')
        txt = open(path).read()
        br = txt.split('mpc.branch = [')[1].split('];')[0]
        G = nx.Graph()
        for line in br.strip().split('\n'):
            line = line.split('%')[0].strip().rstrip(';')
            if not line:
                continue
            v = line.split()
            f, t, x, status = int(float(v[0])), int(float(v[1])), float(v[3]), float(v[10])
            if f != t and status > 0:
                bsus = 1.0 / x
                if G.has_edge(f, t):
                    G[f][t]['b'] += bsus
                else:
                    G.add_edge(f, t, b=bsus)
    elif name.startswith('knn'):
        # k-nearest-neighbour graph of fixed random points in the unit square (k = digits after 'knn', n = 300)
        k = int(name[3:]); npts = 300
        pts = rng.random((npts, 2))
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        G = nx.Graph()
        for i in range(npts):
            for j in np.argsort(d2[i])[1:k + 1]:
                G.add_edge(i, int(j))
    elif name.startswith('barbell'):
        k = int(name[7:]); G = nx.barbell_graph(k, 0)
    elif name.startswith('complete'):
        G = nx.complete_graph(int(name[8:]))
    elif name == 'minnesota':
        path = os.path.join(data_root(root), 'minnesota_edges.txt')
        G = nx.Graph(); G.add_edges_from([tuple(map(int, l.split())) for l in open(path)])
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    else:
        raise ValueError(name)
    G = nx.convert_node_labels_to_integers(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    e = np.array([(min(u, v), max(u, v)) for u, v in G.edges()])
    bw = np.array([G[u][v].get('b', np.nan) for u, v in G.edges()])
    return G.number_of_nodes(), e[:, 0], e[:, 1], bw


def make_teacher(ops, teacher, real_w, rng, dtype=torch.float64, device='cpu'):
    """Teacher conductances w_star in the Kirchhoff cone of the graph of `ops` (see the module docstring)."""
    m = ops.m
    kind = teacher[:4] if teacher == 'real' else teacher[:3]
    dec = 0.0 if teacher == 'real' else float(teacher[3:])
    neg_frac = {'sgn': 0.6, 'sgm': 0.3}.get(kind, 0.0)
    if kind == 'real':
        ws = torch.tensor(real_w, dtype=dtype, device=device)
        ws = ws / ws.abs().median()          # per-unit scaling does not change the problem; median conductance 1
    else:
        ws = torch.tensor(10 ** rng.uniform(-dec / 2, dec / 2, size=m), dtype=dtype, device=device)
    if kind in ('sgn', 'sgm'):
        # flip a fraction of non-bridge edges to negative weights while keeping L(w*) positive definite on 1-perp
        R = ops.resistances(ws)
        lev = (ws * R).cpu().numpy()
        cand = np.where(lev < 0.5)[0]
        pick = rng.choice(cand, size=max(1, len(cand) // 8), replace=False)
        wt = ws.clone()
        for e in pick:
            trial = wt.clone()
            # stable iff |w_e| < 1/R_e(G - e) (single-edge criterion); use a fraction of the limit, then re-check
            trial[e] = 0.0
            if not ops.in_cone(trial):
                continue
            Re = float(ops.resistances(trial)[e])
            trial[e] = -neg_frac / Re
            if ops.in_cone(trial):
                wt = trial
        ws = wt
    return ws


def problem(graph, teacher, root=None, device='cpu', dtype=torch.float64):
    """(n, src, dst, ops, w_star) of one teacher problem, exactly as run_teacher.py builds it."""
    from variogramadam import GraphOps
    rng = np.random.default_rng(SEED)
    n, src, dst, real_w = build_graph(graph, rng, root)
    ops = GraphOps(src, dst, n, device=device)
    ws = make_teacher(ops, teacher, real_w, rng, dtype, device)
    return n, src, dst, ops, ws
