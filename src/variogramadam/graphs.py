"""Graphs used in the experiments, as edge lists (n, src, dst) for GraphOps.

    pixel_graph(k, radius)   k x k pixel grid; two pixels are joined when their distance is at most radius
                             (radius 1: 4-neighbour grid; sqrt(2): with diagonals; 2: 12 neighbours; 3: 28 neighbours)
"""
import numpy as np


def pixel_graph(k, radius):
    """(n, src, dst) of the k x k pixel graph (row-major pixel numbering, src < dst)."""
    coords = np.array([(i // k, i % k) for i in range(k * k)])
    src, dst = [], []
    for i in range(k * k):
        for j in range(i + 1, k * k):
            if np.linalg.norm(coords[i] - coords[j]) <= radius + 1e-9:
                src.append(i); dst.append(j)
    return k * k, np.array(src), np.array(dst)
