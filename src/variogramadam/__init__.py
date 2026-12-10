"""VariogramAdam: adaptive optimization of signed edge weights (conductances) on the Kirchhoff cone.

    import torch
    from variogramadam import GraphOps, VariogramAdam

    ops = GraphOps(src, dst, n)                                # fixed graph: edge endpoints and number of nodes
    w = torch.ones(ops.m, dtype=torch.float64, requires_grad=True)
    opt = VariogramAdam(ops, w, lr=0.3)                        # Adam in the resistance frame, trust radius 0.5
    loss = f(w); g, = torch.autograd.grad(loss, w)
    opt.step(g)                                                # w stays in the Kirchhoff cone for every step size

VariogramAdamN is the natural-gradient variant (Fisher scoring with a trust region for Gaussian free fields). The
baselines of the paper are EdgeAdam (Adam on raw weights: free, with backtracking into the cone, or clamped at zero),
LogAdam (Adam on log-weights), LBFGSCone and DampedNewton; make_edge_optimizer(name, ops, w, lr) builds every
optimizer under the names used by the experiment scripts and the result files (see METHODS).
"""
from .graphops import GraphOps, OutsideCone
from .optim import (KAdam, VariogramAdam, VariogramAdamN, NaturalMomentum, EdgeVariogramAdam, EdgeAdam, LogAdam,
                    LBFGSCone, DampedNewton, kirchhoff_cap, make_edge_optimizer, make, METHODS)
from .functional import (laplacian, in_cone, effective_resistance, transfer_currents, kirchhoff_metric,
                         kirchhoff_potential, kirchhoff_norm, spectral_range, edge_energies, gff_nll)
from .graphs import pixel_graph

__version__ = '0.1.0'

__all__ = ['GraphOps', 'OutsideCone', 'VariogramAdam', 'VariogramAdamN', 'KAdam', 'NaturalMomentum',
           'EdgeVariogramAdam', 'EdgeAdam', 'LogAdam', 'LBFGSCone', 'DampedNewton', 'kirchhoff_cap',
           'make_edge_optimizer', 'make', 'METHODS', 'laplacian', 'in_cone', 'effective_resistance',
           'transfer_currents', 'kirchhoff_metric', 'kirchhoff_potential', 'kirchhoff_norm', 'spectral_range',
           'edge_energies', 'gff_nll', 'pixel_graph']
