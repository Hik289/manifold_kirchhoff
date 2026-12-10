"""Wall-clock time of one step of every method (one CPU thread, double precision): the timings of the cost table.

One step = Cholesky factorization of L(w) + P, the Gaussian-free-field objective <w, R*> - log det(L(w) + P) and its
gradient by autograd, and the update of the method. The median over steps 6-25 is reported in milliseconds for the
Les Miserables graph (77 nodes, 254 edges) and the 16 x 16 (radius 3, 3026 edges) and 32 x 32 (radius 2, 5826 edges)
pixel graphs. VariogramAdam-N ('ours_ng': the natural-gradient step, here with the trust radius 0.5, which does not
change the cost), which factors the m x m metric, is skipped on graphs with more than 4000 edges. The timings of the
paper are in results/bench_cost.json.

usage: python experiments/bench_cost.py [--out runs/bench_cost.json]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import runs_root
from variogramadam import GraphOps, make_edge_optimizer, pixel_graph

torch.set_num_threads(1)
METHODS = ['adam', 'adam_bt', 'logadam', 'adam_clamp', 'kadam_d', 'ours_ng']


def graph_nx(G):
    import networkx as nx
    G = nx.convert_node_labels_to_integers(G)
    e = np.array([(min(u, v), max(u, v)) for u, v in G.edges()])
    return G.number_of_nodes(), e[:, 0], e[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(runs_root(), 'bench_cost.json'))
    ap.add_argument('--steps', type=int, default=25)
    a = ap.parse_args()
    import networkx as nx
    out = {}
    for name, (n, src, dst) in [('lesmis', graph_nx(nx.les_miserables_graph())), ('patch16_r3', pixel_graph(16, 3.0)),
                                ('patch32_r2', pixel_graph(32, 2.0))]:
        ops = GraphOps(src, dst, n)
        rng = np.random.default_rng(0)
        target = torch.tensor(np.exp(rng.normal(size=ops.m)), dtype=torch.float64)
        Rt = ops.resistances(target)
        res = {}
        for meth in METHODS:
            if meth == 'ours_ng' and ops.m > 4000:
                continue
            w = torch.nn.Parameter(torch.ones(ops.m, dtype=torch.float64))
            lr = 0.01 if meth.startswith('adam') else (2.0 if meth == 'ours_ng' else 0.1)
            opt = make_edge_optimizer(meth, ops, w, lr)
            times = []
            for t in range(a.steps):
                t0 = time.perf_counter()
                w.grad = None
                C = torch.linalg.cholesky(ops.laplacian(w) + ops.P)
                loss = (w * Rt).sum() - 2 * torch.log(torch.diagonal(C)).sum()
                loss.backward()
                g = w.grad.detach().clone(); w.grad = None
                opt.step(g)
                times.append(time.perf_counter() - t0)
            res[meth] = 1000 * float(np.median(times[5:]))
        out[name] = dict(n=n, m=int(ops.m), ms=res)
        print(name, n, ops.m, {k: round(v, 1) for k, v in res.items()}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
