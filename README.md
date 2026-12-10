<div align="center">
  <h1>VariogramAdam: Stable Adaptive Optimization of Gaussian Graphical Models with Signed Edge Weights</h1>
  <p>
    <a href="#-citation"><img alt="ICML 2027 submission" src="https://img.shields.io/badge/ICML%202027-submission-1f4e9c.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white"></a>
    <a href="#-tests"><img alt="Tests: pytest" src="https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
  </p>
  <p>Official code for an Adam-type optimizer that fits Laplacian Gaussian graphical models with signed edge weights<br>and keeps every iterate a valid model, for every step size.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-main-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-the-paper"><b>Reproducing the Paper</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Nonnegative edge weights keep a Laplacian Gaussian model valid, but they exclude the repulsive couplings that
> data can need. VariogramAdam lets every weight take either sign: it runs Adam in units of the effective
> resistance of each edge and caps every step with a spectral trust region, so that every iterate is a valid model.

<p align="center">
  <img src="assets/variogramadam_update.png" width="96%" alt="One VariogramAdam update: resistances from one Cholesky factorization, Adam in the resistance frame, and a spectral trust region that keeps every iterate in the Kirchhoff cone">
</p>

## 📌 At A Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Fit a Gaussian graphical model whose precision matrix is a graph Laplacian $L(w)=\sum_e w_e\,b_eb_e^\top$ with signed edge weights. The model is valid only on the *Kirchhoff cone* $\mathcal K$, a convex cone whose boundary moves with every edge. |
| **Method** | **VariogramAdam**: Adam in units of each edge's effective resistance (the model variogram across the edge), with a spectral trust region. **VariogramAdam-N**: Fisher scoring with the same trust region. |
| **Guarantees** | Every iterate is a valid model for every step size; better conditioning than log-weights; logarithmic dependence on the dynamic range on trees; stationarity at Adam's rate. |
| **Cost** | One Cholesky factorization of the Laplacian per step, about two Adam steps on the graphs of the paper. |
| **Included** | The `variogramadam` package, the experiment scripts, compact records of every run of the paper, the scripts of every figure and table, and tests. |
| **Fast check** | `python -m pytest tests -q` (15 tests, about ten seconds on a CPU). |
| **Figures and tables** | `for f in figures/fig_*.py figures/make_*.py; do python "$f"; done` (no data and no GPU needed). |

## 🧩 Method

On a graph with $n$ nodes and $m$ edges, a Laplacian Gaussian graphical model has the density
$p_w(x)\propto\exp(-\tfrac12x^\top L(w)x)$ on the complement of the constant vectors. With signed weights it is valid
exactly on the Kirchhoff cone

$$\mathcal K=\lbrace w\in\mathbb R^m:\ L(w)\succ0\ \text{on}\ \mathbf 1^\perp\rbrace .$$

VariogramAdam measures every edge in units of its **effective resistance** $R_e(w)=b_e^\top L(w)^+b_e$, which is the
model variogram $\mathbb E_w(x_{e^+}-x_{e^-})^2$ across the edge and the quantity that maximum likelihood matches to
the data. One step from the gradient $g$ of the objective:

```text
R     = effective resistances at w          one Cholesky factorization of L(w)
γ     = g / R                               frame gradient (on a tree: the gradient in log w)
m, v  ← Adam moments of γ                   kept in the frame
u     = -η m̂ / (sqrt(v̂) + ε)                Adam step in the frame
x     = u / R                               back to edge units
w     ← w + min(1, ρ / ‖x‖_w) · x           spectral trust region, ‖x‖_w² = tr((L(w)⁺ L(x))²)
```

The trust region guarantees $(1-\rho)L(w)\preceq L(w+x)\preceq(1+\rho)L(w)$: every eigenvalue of the Laplacian
changes by at most a factor $1\pm\rho$, so the iterate stays in $\mathcal K$ for every step size and every gradient.
**VariogramAdam-N** replaces the diagonal frame by the full Kirchhoff metric $H=\Pi\circ\Pi$ (twice the Fisher
information); for the likelihood it is Fisher scoring with the same trust region and needs no line search.

| Result (exact arithmetic) | Statement |
| :-- | :-- |
| **Validity** | Every iterate lies in $\mathcal K$, for every step size. |
| **Conditioning** | On two $k$-node cliques joined by a bridge, the condition number at the optimum is $k^2/2$ in log-coordinates, $k$ in the resistance frame and $1$ in the Fisher metric. |
| **Dynamic range** | On trees with weights spanning a range $r_w$, sign descent needs $\Omega(r_w/\varepsilon)$ steps on raw weights and $O(\log r_w/\varepsilon)$ in the resistance frame. |
| **Stationarity** | $\frac1T\sum_{t\le T}\mathbb E\Vert\bar\gamma(w_t)\Vert_2^2=O(m\log T/\sqrt T)$ for the frame gradient $\bar\gamma=\nabla f/R$, Adam's rate. |
| **Fisher scoring** | For $\rho\le1/3$, VariogramAdam-N shortens at most $6\,(f(w_0)-f(\hat w))/\rho^2$ steps and then converges quadratically, with no objective evaluations. |

## 📊 Main Results

Every configuration of problem, method and step size was run once, for 2000 iterations (or epochs) in double
precision; each method is reported at the step size with the lowest final training objective.

**Robust to the step size.** Sixteen planted models (IEEE power grids, social networks, a grid, a nearest-neighbour
graph, a complete graph and a barbell, with positive and with signed weights), eleven step sizes from $10^{-3}$ to
$10^{2}$, 176 runs per method. A run fails when an iterate leaves the cone or the objective diverges.

| Method | Failed runs | Runs below suboptimality $10^{-6}$ |
|:--|--:|--:|
| Adam | 103 / 176 (59%) | 9 |
| Adam + clamping at zero | 95 / 176 (54%) | 9 |
| Adam on log-weights | 48 / 176 (27%) | 8 |
| Adam + backtracking into the cone | 0 / 176 | 30 |
| **VariogramAdam** | **0 / 176** | **62** |

**Better fits on image patches.** Test negative log-likelihood (nats per pixel, lower is better) of models of
16×16 patches with one weight per pair of pixels at distance at most 3, trained on minibatches of 4000 patches;
*w ≥ 0* is the better of Adam + clamping and Adam on log-weights, and × means that every step size left the cone.

| Data | w ≥ 0 | Adam | Adam + backtracking | VariogramAdam | VariogramAdam-N |
|:--|--:|--:|--:|--:|--:|
| CIFAR-10 | 0.579 | 0.306 | 0.306 | **0.304** | **0.304** |
| SVHN | 0.258 | × | −0.511 | −0.602 | **−0.731** |
| Fashion-MNIST | 0.674 | 0.548 | 0.548 | 0.548 | 0.548 |

Signed weights lower the test NLL by up to one nat per pixel. On SVHN, VariogramAdam reaches the final likelihood of
Adam + backtracking in a quarter of the epochs and less than half of the time, and ends 0.09 nats per pixel lower;
VariogramAdam-N, at a higher cost per step, ends 0.22 lower.

<details>
<summary><b>Test NLL of every image-patch model</b> (exact gradients and minibatches)</summary>

p², r: patch size and radius of the graph; L-BFGS needs exact gradients; –: not run; bold: within 0.001 nats of the
best, unless all signed-weight methods tie.

| Data | Gradients | p², r | w ≥ 0 | Adam | Adam + bt | L-BFGS | VariogramAdam | VariogramAdam-N |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| CIFAR-10 | exact, 2000 iterations | 16², 2 | 0.579 | 0.361 | 0.360 | 0.360 | 0.360 | 0.360 |
| CIFAR-10 | exact, 2000 iterations | 16², 3 | 0.579 | 0.334 | 0.317 | **0.304** | 0.307 | **0.304** |
| CIFAR-10 | exact, 2000 iterations | 32², 2 | 0.363 | 0.130 | **0.120** | – | **0.120** | **0.120** |
| SVHN | exact, 2000 iterations | 16², 2 | 0.258 | −0.228 | −0.327 | **−0.416** | −0.389 | **−0.415** |
| SVHN | exact, 2000 iterations | 16², 3 | 0.258 | 0.079 | −0.351 | −0.638 | −0.515 | **−0.731** |
| SVHN | exact, 2000 iterations | 32², 2 | 0.018 | −0.218 | −0.522 | – | −0.599 | **−0.686** |
| Fashion-MNIST | exact, 2000 iterations | 16², 2 | 0.674 | 0.559 | 0.559 | 0.559 | 0.559 | 0.559 |
| Fashion-MNIST | exact, 2000 iterations | 16², 3 | 0.674 | 0.548 | 0.548 | 0.548 | 0.548 | 0.548 |
| CIFAR-10 | minibatches, 2000 epochs | 16², 2 | 0.579 | 0.360 | 0.360 | – | 0.360 | 0.360 |
| CIFAR-10 | minibatches, 2000 epochs | 16², 3 | 0.579 | 0.306 | 0.306 | – | **0.304** | **0.304** |
| SVHN | minibatches, 2000 epochs | 16², 2 | 0.258 | × | −0.399 | – | −0.411 | **−0.415** |
| SVHN | minibatches, 2000 epochs | 16², 3 | 0.258 | × | −0.511 | – | −0.602 | **−0.731** |
| Fashion-MNIST | minibatches, 2000 epochs | 16², 2 | 0.674 | 0.559 | 0.559 | – | 0.559 | 0.559 |
| Fashion-MNIST | minibatches, 2000 epochs | 16², 3 | 0.674 | 0.548 | 0.548 | – | 0.548 | 0.548 |

</details>

<details>
<summary><b>Final suboptimality on the sixteen planted models</b> (each method at its best step size)</summary>

Newton: damped Newton with a line search, a reference that needs exact gradients and the $m\times m$ Hessian.

| Graph | Weights | Adam | Adam + clamp | Adam + bt | log-Adam | L-BFGS | Newton | VariogramAdam | VariogramAdam-N |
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

`python scripts/summarize_results.py --markdown` prints these tables, and the inpainting and ablation tables, from
the run records in [`results/`](results).

## 📦 Repository Scope

- `src/variogramadam/`: the optimizers (`optim.py`), graph operations with one Cholesky factorization per step
  (`graphops.py`), resistances, transfer currents, the Kirchhoff metric and the likelihood (`functional.py`), and
  pixel graphs (`graphs.py`).
- `experiments/`: planted models (`run_teacher.py`, `teacher_problems.py`), Gaussian free fields of image patches
  (`run_gmrf.py`), the cost benchmark (`bench_cost.py`), data download, job lists and a job queue.
- `results/`: compact records of every run of the paper (`teacher/`, `gff/`, `minibatch/`), timings and the
  numerical checks of the theory.
- `figures/`: the scripts of every figure and table of the paper and of the figure above; output in `figures/output/`.
- `scripts/`: collection of raw runs into `results/`, the summary tables, and the numerical verification of the theory.
- `tests/`: unit tests of the geometry, the step guarantee, the tree reduction, the likelihood and every baseline.

Datasets, raw run folders and caches are not tracked; see [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md).

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_kirchhoff.git
cd manifold_kirchhoff

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .                       # the optimizer: torch, numpy, scipy
python -m pip install -e ".[experiments,dev]"    # experiments, figures and tests: networkx, torchvision, matplotlib, pytest
```

## 🚀 Quick Start

Fit a Gaussian free field with signed weights to samples on an 8×8 pixel grid:

```python
import torch
from variogramadam import GraphOps, VariogramAdam, pixel_graph, edge_energies, gff_nll, in_cone

# N samples of an 8 x 8 field, one per row: here a smooth random field, in practice image patches
X = torch.randn(4000, 8, 8, dtype=torch.float64).cumsum(1).cumsum(2).reshape(4000, 64)
X = X - X.mean(1, keepdim=True)

n, src, dst = pixel_graph(8, radius=2)          # one weight per pair of pixels at distance at most 2
ops = GraphOps(src, dst, n)
e = edge_energies(ops, X)                       # mean squared difference across every edge

w = torch.ones(ops.m, dtype=torch.float64, requires_grad=True)
opt = VariogramAdam(ops, w, lr=1.0)             # trust radius rho = 0.5
for t in range(2000):
    loss = gff_nll(ops, w, e)                   # negative log-likelihood per sample
    g, = torch.autograd.grad(loss, w)
    opt.step(g)                                 # w stays in the Kirchhoff cone for every step size

print(f"NLL {loss.item():.3f}, {(w < 0).sum().item()} of {ops.m} weights negative, valid: {in_cone(ops, w)}")
```

About half of the weights end negative, and every iterate is a valid model. On the same data, Adam on the raw
weights (`EdgeAdam(ops, w, lr, mode='free')`) leaves the cone after about ten steps at `lr=0.1` and about a hundred at
`lr=0.01`.

The other optimizers of the paper share this interface: `VariogramAdamN` (Fisher scoring with a trust region),
`EdgeAdam` (Adam on raw weights: `mode='free'`, `'backtrack'` for backtracking into the cone, `'clamp'` for
clamping at zero), `LogAdam`, `LBFGSCone` and `DampedNewton`. `make_edge_optimizer(name, ops, w, lr)` builds each of them under
the name used in the experiment scripts and the run records (see `METHODS`).

## 🧪 Reproducing the Paper

**Figures and tables.** Every script reads the compact run records in `results/`, needs no data and no GPU, and
writes to `figures/output/`:

```bash
for f in figures/fig_*.py figures/make_*.py; do python "$f"; done
GFF_DS=svhn python figures/fig_gff.py
python scripts/verify_theory.py                  # numerical verification of the theory, a few seconds on one core
python scripts/summarize_results.py              # the main tables as text (--markdown for the tables above)
```

| In the paper | Script |
| :-- | :-- |
| One step of the method (overview figure) | `figures/fig_overview.py` (TikZ, needs `pdflatex`) |
| Geometry of the cone and why rescaling helps | `figures/fig_theory.py` (measurements: `figures/mechanism.py`) |
| Step-size robustness on the planted models | `figures/fig_stepsize.py` |
| Image patches with minibatch gradients | `figures/fig_gff_mb.py`, `figures/fig_minibatch.py` |
| Training curves on the planted models | `figures/fig_teacher.py` |
| Image patches with exact gradients | `GFF_DS=svhn python figures/fig_gff.py` |
| Result tables and the numbers quoted in the text | `figures/make_results_tex.py`, `figures/make_minibatch_tex.py` |
| Ablation | `figures/make_ablation.py` |
| Numerical checks of the predictions | `figures/make_appendix_tables.py` |
| Numerical verification of the theory | `scripts/verify_theory.py` |
| Cost per step | `experiments/bench_cost.py` |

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

The tests check that:

- signed examples are classified correctly as inside or outside the cone;
- the gradient of $-\log\det$ is $-R$ and its Hessian is $\Pi\circ\Pi$, and the local norm matches its trace form;
- a step of local length $r<1$ keeps $(1-r)L(w)\preceq L(w+x)\preceq(1+r)L(w)$, and every VariogramAdam step obeys
  this bound with $r=\rho$;
- VariogramAdam stays in the cone for very large step sizes;
- on a tree, VariogramAdam is Adam on log-weights with a multiplicative update;
- the maximum-likelihood weights match every resistance to its edge energy;
- the planted problems of the experiments are stationary at their planted weights, and every method of the paper
  takes a step.

## 📁 Repository Structure

```text
.
├── assets/
│   └── variogramadam_update.png
├── data/
│   └── DATA_INSTRUCTIONS.md
├── experiments/
│   ├── bench_cost.py
│   ├── download_data.py
│   ├── jobqueue.py
│   ├── make_jobs.py
│   ├── run_gmrf.py
│   ├── run_teacher.py
│   └── teacher_problems.py
├── figures/
│   ├── fig_*.py
│   ├── make_*.py
│   └── output/
├── results/
│   ├── gff/
│   ├── minibatch/
│   └── teacher/
├── scripts/
│   ├── collect_results.py
│   ├── summarize_results.py
│   └── verify_theory.py
├── src/
│   └── variogramadam/
│       ├── functional.py
│       ├── graphops.py
│       ├── graphs.py
│       └── optim.py
├── tests/
├── CITATION.cff
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Runs.** Every configuration of problem, method and step size was run once; each method is reported at the step
  size with the lowest final training objective. All methods see the minibatches in the same order.
- **Precision.** All runs use double precision; the guarantees hold in exact arithmetic, and a Cholesky test of the
  cone guards each step numerically.
- **Data.** Datasets and raw run folders are not tracked. `experiments/download_data.py` recreates the data, and
  `results/` holds the compact records from which every figure and table is regenerated.
- **Paths.** `KIRCH_DATA`, `KIRCH_RUNS` and `KIRCH_FIGURES` move the data, run and figure folders.

## 📝 Citation

```bibtex
@inproceedings{variogramadam2027,
  title     = {VariogramAdam: Stable Adaptive Optimization of Gaussian Graphical Models with Signed Edge Weights},
  author    = {Anonymous},
  booktitle = {International Conference on Machine Learning (ICML), submission},
  year      = {2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
