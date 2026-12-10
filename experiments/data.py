"""Node-classification datasets for run_node.py (exploratory; not reported in the paper), loaded with torch_geometric
and turned into undirected simple graphs with the standard fixed splits.

torch_geometric downloads the datasets on first use into <root>/planetoid, <root>/webkb, <root>/actor and <root>/wiki,
where root is the argument, else $KIRCH_DATA, else data/ at the repository root.
"""
import os

import numpy as np

from common import data_root


def _undirected(edge_index, n):
    ei = edge_index.cpu().numpy()
    a, b = np.minimum(ei[0], ei[1]), np.maximum(ei[0], ei[1])
    keep = a != b
    key = np.unique(a[keep].astype(np.int64) * n + b[keep])
    return (key // n).astype(np.int64), (key % n).astype(np.int64)


def load(name, split=0, root=None):
    """dict(x, y, src, dst, n, num_classes, train, val, test) of Cora, CiteSeer, PubMed (Planetoid splits), Texas,
    Wisconsin, Cornell, Actor, Chameleon or Squirrel (split: index of the Geom-GCN split)."""
    import torch_geometric.transforms as T
    from torch_geometric.datasets import Planetoid, WebKB, Actor, WikipediaNetwork
    ROOT = data_root(root)
    low = name.lower()
    if low in ('cora', 'citeseer', 'pubmed'):
        ds = Planetoid(os.path.join(ROOT, 'planetoid'), {'cora': 'Cora', 'citeseer': 'CiteSeer', 'pubmed': 'PubMed'}[low],
                       transform=T.NormalizeFeatures())
        d = ds[0]
        tr, va, te = d.train_mask, d.val_mask, d.test_mask
    elif low in ('texas', 'wisconsin', 'cornell'):
        ds = WebKB(os.path.join(ROOT, 'webkb'), low.capitalize(), transform=T.NormalizeFeatures())
        d = ds[0]
        tr, va, te = d.train_mask[:, split], d.val_mask[:, split], d.test_mask[:, split]
    elif low == 'actor':
        ds = Actor(os.path.join(ROOT, 'actor'), transform=T.NormalizeFeatures())
        d = ds[0]
        tr, va, te = d.train_mask[:, split], d.val_mask[:, split], d.test_mask[:, split]
    elif low in ('chameleon', 'squirrel'):
        ds = WikipediaNetwork(os.path.join(ROOT, 'wiki'), low, geom_gcn_preprocess=True, transform=T.NormalizeFeatures())
        d = ds[0]
        tr, va, te = d.train_mask[:, split], d.val_mask[:, split], d.test_mask[:, split]
    else:
        raise ValueError(name)
    n = d.num_nodes
    src, dst = _undirected(d.edge_index, n)
    return dict(x=d.x.float(), y=d.y.long(), src=src, dst=dst, n=n, num_classes=int(d.y.max()) + 1,
                train=tr.bool(), val=va.bool(), test=te.bool())
