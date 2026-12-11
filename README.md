<div align="center">
  <h1>Ohm: Stable Adaptive Optimization of Signed Graph Laplacians</h1>
  <p>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg"></a>
  </p>
  <p>Official code for Ohm, an Adam-type optimizer that learns signed edge weights of graph Laplacians<br>and keeps every iterate a valid model, for every step size.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-main-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-the-paper"><b>Reproducing the Paper</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Nonnegative edge weights keep a graph Laplacian valid but rule out repulsive couplings. Ohm lets every weight take
> either sign: it measures each edge in units of its effective resistance (in ohms), runs Adam in these units, and
> caps every step with a spectral trust region, so that every iterate is a valid model.

<p align="center">
  <img src="assets/ohm_overview.png" width="96%" alt="Overview of Ohm: signed weights learned from image patches; the Kirchhoff cone of a triangle with the paths of Adam, Adam on log-weights and Ohm; and one Ohm step in three stages with its spectral guarantee">
</p>
<p align="center"><sub><b>Figure 1.</b> (a) Signs learned from image patches: a pixel attracts its side neighbours and repels the pixels two steps away. (b) Edge weights of a triangle in the plane w₁ + w₂ + w₃ = 1: the valid weights form the Kirchhoff cone 𝒦 (the disk), which contains the nonnegative weights (the inscribed triangle). Toward a planted model with a negative edge, Adam leaves 𝒦, Adam on log-weights stops at w₃ = 0, and Ohm reaches it inside trust regions that shrink near the boundary. (c) One step of Ohm.</sub></p>

## 📌 At A Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Learn the signed edge weights $w$ of a graph Laplacian $L(w)=\sum_e w_e\,b_eb_e^\top$. The model is valid only on the *Kirchhoff cone* $\mathcal K=\lbrace w: L(w)\succ0 \text{ on } \mathbf 1^\perp\rbrace$, whose boundary couples all edges. |
| **Method** | **Ohm**: Adam in units of each edge's effective resistance, with a spectral trust region. **Ohm-N**: Fisher scoring with the same trust region. |
| **Guarantees** | Every iterate is valid for every step size; better conditioning of coupled edges; sign steps logarithmic in the dynamic range on trees; stationarity at Adam's rate. |
| **Cost** | One Cholesky factorization of the Laplacian per step, about two Adam steps on the graphs of the paper. |
| **Fast check** | `python -m pytest tests -q` (about ten seconds on a CPU). |
| **Figures and tables** | `for f in figures/fig_*.py figures/make_*.py; do python "$f"; done` (no data and no GPU needed). |

## 🧩 Method

On a connected graph with $n$ nodes and $m$ edges, the Laplacian Gaussian graphical model has the density
$p_w(z)\propto\exp(-\tfrac12z^\top L(w)z)$ on $\mathbf 1^\perp$; a positive weight couples two nodes attractively, a
negative weight repulsively. With signed weights the model is valid exactly on the Kirchhoff cone $\mathcal K$.

Ohm measures every edge in units of its **effective resistance** $R_e(w)=b_e^\top L(w)^+b_e$, the gradient of the
log-determinant barrier of $\mathcal K$. One step from the gradient $g$ of the objective:

```text
R     = effective resistances at w          one Cholesky factorization of L(w)
γ     = g / R                               gradient in resistance units (on a tree: the gradient in log w)
m, v  ← Adam moments of γ                   kept in resistance units
u     = -η m̂ / (sqrt(v̂) + ε)                Adam step
x     = u / R                               back to edge units
w     ← w + min(1, ρ / ‖x‖_w) · x           spectral trust region, ‖x‖_w² = tr((L(w)⁺ L(x))²)
```

The trust region guarantees $(1-\rho)L(w)\preceq L(w+x)\preceq(1+\rho)L(w)$: every eigenvalue of the Laplacian
changes by at most a factor $1\pm\rho$, so the iterate stays in $\mathcal K$ for every step size and every gradient.
**Ohm-N** replaces the diagonal rescaling by the full Kirchhoff metric $H=\Pi\circ\Pi$ (twice the Fisher information);
for the likelihood it is Fisher scoring with the same trust region and needs no line search.

| Result (exact arithmetic) | Statement |
| :-- | :-- |
| **Validity** | Every iterate lies in $\mathcal K$, for every step size. |
| **Conditioning** | On two $k$-node cliques joined by a bridge, the condition number at the optimum is $k^2/2$ in log-weights, $k$ in resistance units and $1$ in the Kirchhoff metric. |
| **Dynamic range** | On trees with weights spanning a range $r_w$, sign descent needs $\Omega(r_w/\varepsilon)$ steps on raw weights and $O(\log r_w/\varepsilon)$ in resistance units. |
| **Stationarity** | $\frac1T\sum_{t\le T}\mathbb E\Vert\nabla f(w_t)/R(w_t)\Vert_2^2=O(m\log T/\sqrt T)$, the rate of Adam, for the gradient in resistance units. |
| **Fisher scoring** | For $\rho\le1/3$, Ohm-N shortens at most $6\,(f(w_0)-f(\hat w))/\rho^2$ steps and then converges quadratically. |

## 📊 Main Results

**Robust to the step size.** Sixteen planted models (IEEE power grids, social networks, a grid, a nearest-neighbour
graph, a complete graph and a barbell, with positive and with signed weights), eleven step sizes from $10^{-3}$ to
$10^{2}$, 176 runs per method. A run fails when an iterate leaves the cone or the objective diverges.

| Method | Failed runs | Accurate runs (below $10^{-6}$) |
|:--|--:|--:|
| Adam | 103 / 176 (59%) | 9 |
| Adam + clamping at zero | 95 / 176 (54%) | 9 |
| Adam on log-weights | 48 / 176 (27%) | 8 |
| Adam + backtracking into the cone | 0 / 176 | 30 |
| **Ohm** | **0 / 176** | **62** |

**Better fits on image patches.** Test negative log-likelihood (nats per pixel, lower is better) of models of
16×16 patches with one weight per pair of pixels at distance at most 3, trained on minibatches of 4000 patches;
*Nonneg.* is the better of Adam + clamping and Adam on log-weights, which keep w ≥ 0, and × means that every step size
left the cone.

| Data | Nonneg. | Adam | Adam + backtracking | Ohm | Ohm-N |
|:--|--:|--:|--:|--:|--:|
| CIFAR-10 | 0.579 | 0.306 | 0.306 | **0.304** | **0.304** |
| SVHN | 0.258 | × | −0.511 | −0.602 | **−0.731** |
| Fashion-MNIST | 0.674 | 0.548 | 0.548 | 0.548 | 0.548 |

Signed weights lower the test NLL by up to one nat per pixel. On SVHN, Ohm reaches the final likelihood of
Adam + backtracking in a quarter of the epochs and ends 0.09 nats per pixel lower; Ohm-N, at a higher cost per step,
ends 0.22 lower.

<details>
<summary><b>Test NLL of every image-patch model</b> (exact gradients and minibatches)</summary>

p, r: patches of p × p pixels with edges between pixels at distance at most r; Nonneg.: the better of Adam + clamping
and Adam on log-weights; L-BFGS needs exact gradients; –: not run; bold: within 0.001 nats of the best, unless all
signed-weight methods tie.

| Data | Gradients | p, r | Nonneg. | Adam | Adam + bt | L-BFGS | Ohm | Ohm-N |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| CIFAR-10 | exact, 2000 iterations | 16, 2 | 0.579 | 0.361 | 0.360 | 0.360 | 0.360 | 0.360 |
| CIFAR-10 | exact, 2000 iterations | 16, 3 | 0.579 | 0.334 | 0.317 | **0.304** | 0.307 | **0.304** |
| CIFAR-10 | exact, 2000 iterations | 32, 2 | 0.363 | 0.130 | **0.120** | – | **0.120** | **0.120** |
| SVHN | exact, 2000 iterations | 16, 2 | 0.258 | −0.228 | −0.327 | **−0.416** | −0.389 | **−0.415** |
| SVHN | exact, 2000 iterations | 16, 3 | 0.258 | 0.079 | −0.351 | −0.638 | −0.515 | **−0.731** |
| SVHN | exact, 2000 iterations | 32, 2 | 0.018 | −0.218 | −0.522 | – | −0.599 | **−0.686** |
| Fashion-MNIST | exact, 2000 iterations | 16, 2 | 0.674 | 0.559 | 0.559 | 0.559 | 0.559 | 0.559 |
| Fashion-MNIST | exact, 2000 iterations | 16, 3 | 0.674 | 0.548 | 0.548 | 0.548 | 0.548 | 0.548 |
| CIFAR-10 | minibatches, 2000 epochs | 16, 2 | 0.579 | 0.360 | 0.360 | – | 0.360 | 0.360 |
| CIFAR-10 | minibatches, 2000 epochs | 16, 3 | 0.579 | 0.306 | 0.306 | – | **0.304** | **0.304** |
| SVHN | minibatches, 2000 epochs | 16, 2 | 0.258 | × | −0.399 | – | −0.411 | **−0.415** |
| SVHN | minibatches, 2000 epochs | 16, 3 | 0.258 | × | −0.511 | – | −0.602 | **−0.731** |
| Fashion-MNIST | minibatches, 2000 epochs | 16, 2 | 0.674 | 0.559 | 0.559 | – | 0.559 | 0.559 |
| Fashion-MNIST | minibatches, 2000 epochs | 16, 3 | 0.674 | 0.548 | 0.548 | – | 0.548 | 0.548 |

</details>

<details>
<summary><b>Final suboptimality on the sixteen planted models</b> (each method at its best step size)</summary>

Newton: damped Newton with a line search, a reference that needs exact gradients and the $m\times m$ Hessian.

| Graph | Weights | Adam | Adam + clamp | Adam + bt | log-Adam | L-BFGS | Newton | Ohm | Ohm-N |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| IEEE 57-bus | real | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ |
| IEEE 118-bus | real | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ |
| IEEE 300-bus | positive | 6.4·10⁻² | 6.4·10⁻² | 8.6·10⁻⁵ | 3.8·10⁻⁶ | 7.4·10⁻² | **<10⁻¹⁴** | 9.6·10⁻⁸ | **<10⁻¹⁴** |
| IEEE 300-bus | signed | 6.5·10⁻² | 6.6·10⁻² | 6.2·10⁻⁵ | 1.4·10⁻³ | 7.5·10⁻² | **<10⁻¹⁴** | 7.5·10⁻⁷ | **<10⁻¹⁴** |
| Les Misérables | positive | 2.7·10⁻² | 2.7·10⁻² | **<10⁻¹⁴** | 4.6·10⁻⁶ | 1.1·10⁻³ | **<10⁻¹⁴** | 3.1·10⁻⁸ | **<10⁻¹⁴** |
| Les Misérables | signed | 2.9·10⁻² | 4.4·10⁻² | 2.3·10⁻⁶ | 1.7·10⁻² | 1.4·10⁻³ | **<10⁻¹⁴** | 2.1·10⁻⁸ | **<10⁻¹⁴** |
| Karate club | positive | 2.5·10⁻² | 2.5·10⁻² | **<10⁻¹⁴** | 2.1·10⁻⁵ | 1.8·10⁻⁴ | **<10⁻¹⁴** | 1.4·10⁻⁴ | **<10⁻¹⁴** |
| Karate club | signed | 2.5·10⁻² | 3.0·10⁻² | **<10⁻¹⁴** | 6.7·10⁻³ | 2.2·10⁻⁴ | **<10⁻¹⁴** | 1.5·10⁻⁴ | **<10⁻¹⁴** |
| Grid 20×20 | positive | 1.1·10⁻¹ | 1.1·10⁻¹ | 3.0·10⁻⁸ | 1.2·10⁻⁵ | 6.9·10⁻³ | **<10⁻¹⁴** | 1.3·10⁻⁵ | **<10⁻¹⁴** |
| Grid 20×20 | signed | 1.2·10⁻¹ | 7.4·10⁻² | 3.0·10⁻⁸ | 4.8·10⁻³ | 2.6·10⁻² | **<10⁻¹⁴** | 4.6·10⁻⁵ | **<10⁻¹⁴** |
| 10-NN graph | positive | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | 3.0·10⁻⁶ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ |
| 10-NN graph | signed | 1.8·10⁰ | 1.9·10⁻¹ | 1.2·10⁻² | 1.7·10⁻¹ | 2.5·10⁻² | **<10⁻¹⁴** | 3.1·10⁻² | **<10⁻¹⁴** |
| K₃₀ | positive | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | 1.9·10⁻⁶ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ |
| K₃₀ | signed | 3.7·10⁰ | 7.8·10⁻¹ | 1.8·10⁻¹ | 7.8·10⁻¹ | 1.1·10⁻² | **<10⁻¹⁴** | 2.0·10⁻¹ | **<10⁻¹⁴** |
| Barbell 2× K₁₅ | positive | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | 2.6·10⁻⁶ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ | <10⁻¹⁴ |
| Barbell 2× K₁₅ | signed | 2.6·10⁻³ | 6.3·10⁻² | 1.5·10⁻⁸ | 6.3·10⁻² | **<10⁻¹⁴** | **<10⁻¹⁴** | 7.2·10⁻⁷ | **<10⁻¹⁴** |

</details>

`python scripts/summarize_results.py --markdown` prints these tables from the run records in [`results/`](results).

## 📦 Repository Scope

- `src/ohm/`: the optimizers (`optim.py`), graph operations with one Cholesky factorization per step (`graphops.py`),
  resistances, transfer currents, the Kirchhoff metric and the likelihood (`functional.py`), and pixel graphs
  (`graphs.py`).
- `experiments/`: planted models, Gaussian graphical models of image patches, the cost benchmark, data download and
  a job queue.
- `results/`: compact records of every run of the paper and the numerical checks of the theory.
- `figures/`: the scripts of every figure and table of the paper; output in `figures/output/`.
- `scripts/`: collection of raw runs, summary tables, and the numerical verification of the theory.
- `tests/`: geometry, the step guarantee, the tree reduction, the likelihood and every baseline.

Datasets, raw run folders and caches are not tracked; see [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md).

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_kirchhoff.git
cd manifold_kirchhoff

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .                       # the optimizer: torch, numpy, scipy
python -m pip install -e ".[experiments,dev]"    # experiments, figures and tests
```

## 🚀 Quick Start

Fit a Gaussian graphical model with signed weights to samples on an 8×8 pixel grid:

```python
import torch
from ohm import GraphOps, Ohm, pixel_graph, edge_energies, gff_nll, in_cone

# N samples of an 8 x 8 field, one per row: here a smooth random field, in practice image patches
Z = torch.randn(4000, 8, 8, dtype=torch.float64).cumsum(1).cumsum(2).reshape(4000, 64)
Z = Z - Z.mean(1, keepdim=True)

n, src, dst = pixel_graph(8, radius=2)          # one weight per pair of pixels at distance at most 2
ops = GraphOps(src, dst, n)
e = edge_energies(ops, Z)                       # mean squared difference across every edge

w = torch.ones(ops.m, dtype=torch.float64, requires_grad=True)
opt = Ohm(ops, w, lr=1.0)                       # trust radius rho = 0.5
for t in range(2000):
    loss = gff_nll(ops, w, e)                   # negative log-likelihood per sample
    g, = torch.autograd.grad(loss, w)
    opt.step(g)                                 # w stays in the Kirchhoff cone for every step size

print(f"NLL {loss.item():.3f}, {(w < 0).sum().item()} of {ops.m} weights negative, valid: {in_cone(ops, w)}")
```

About half of the weights end negative, and every iterate is a valid model. The other optimizers of the paper share
this interface: `OhmN` (Fisher scoring with a trust region), `EdgeAdam` (Adam on raw weights: `mode='free'`,
`'backtrack'` or `'clamp'`), `LogAdam`, `LBFGSCone` and `DampedNewton`; `make_edge_optimizer(name, ops, w, lr)` builds
each of them under the name used in the experiment scripts (see `METHODS`).

## 🧪 Reproducing the Paper

**Figures and tables.** Every script reads the compact run records in `results/`, needs no data and no GPU, and
writes to `figures/output/`:

```bash
for f in figures/fig_*.py figures/make_*.py; do python "$f"; done
GFF_DS=svhn python figures/fig_gff.py
python scripts/verify_theory.py                  # numerical verification of the theory, a few seconds
python scripts/summarize_results.py              # the main tables as text (--markdown for the tables above)
```

| In the paper | Script |
| :-- | :-- |
| Figure 1 (overview) | `figures/fig_overview.py` (TikZ, typeset with `pdflatex`) |
| Figure 2 (barbells, dynamic range) | `figures/fig_theory.py` (measurements: `figures/mechanism.py`) |
| Figure 3 (step-size sweeps) | `figures/fig_stepsize.py` |
| Figure 4 (image patches, minibatches) | `figures/fig_gff_mb.py` |
| Figures 5–7 (appendix) | `figures/fig_teacher.py`, `GFF_DS=svhn python figures/fig_gff.py`, `figures/fig_minibatch.py` |
| Result tables and numbers in the text | `figures/make_results_tex.py`, `figures/make_minibatch_tex.py`, `figures/make_ablation.py` |
| Numerical checks | `figures/make_appendix_tables.py`, `scripts/verify_theory.py` |
| Time per step | `experiments/bench_cost.py` |

**Experiments.** To rerun the experiments themselves:

```bash
python experiments/download_data.py                        # CIFAR-10, SVHN, Fashion-MNIST and MATPOWER cases into data/
python experiments/make_jobs.py all                        # job lists of the three waves (teacher, gff, minibatch) in runs/
python experiments/jobqueue.py runs/jobs_teacher.txt 4 32  # 4 jobs per GPU and 32 CPU jobs; likewise for gff and minibatch
python scripts/collect_results.py                          # raw run records in runs/ -> compact records in results/
```

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check that signed examples are classified correctly as inside or outside the cone; that the gradient of
$-\log\det$ is $-R$ and its Hessian is $\Pi\circ\Pi$; that every Ohm step keeps
$(1-\rho)L(w)\preceq L(w+x)\preceq(1+\rho)L(w)$, also for very large step sizes; that on a tree Ohm is Adam on
log-weights; that maximum likelihood matches every resistance to its edge energy; and that every method of the paper
takes a step.

## 📁 Repository Structure

```text
.
├── assets/                  # the overview figure of this README
├── data/                    # DATA_INSTRUCTIONS.md
├── experiments/             # planted models, image patches, cost benchmark, job queue
├── figures/                 # scripts of every figure and table; output/ for their files
├── results/                 # compact records of every run of the paper
├── scripts/                 # collection, summary tables, numerical verification
├── src/ohm/                 # functional.py, graphops.py, graphs.py, optim.py
├── tests/
├── CITATION.cff
├── pyproject.toml
└── requirements.txt
```

## 📝 Citation

```bibtex
@inproceedings{ohm2027,
  title     = {Ohm: Stable Adaptive Optimization of Signed Graph Laplacians},
  author    = {Anonymous},
  booktitle = {International Conference on Machine Learning (ICML), submission},
  year      = {2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
