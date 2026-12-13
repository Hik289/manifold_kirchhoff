<div align="center">
  <h1>Ohm: Stable Adaptive Optimization<br>of Signed Graph Laplacians</h1>
  <p>
    <a href="#-citation"><img alt="ICML 2027 submission" src="https://img.shields.io/badge/ICML%202027-submission-1f4e8c.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg"></a>
  </p>
  <p>Official PyTorch implementation of <b>Ohm</b>, an Adam-type optimizer for the signed edge weights of graph Laplacians<br>that keeps every iterate a valid model, at every step size.</p>
  <p>
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-main-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-the-paper"><b>Reproducing the Paper</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Nonnegative edge weights keep a graph Laplacian valid but make every coupling attractive. Ohm lets each weight take
> either sign: it measures every edge in units of its effective resistance (in ohms, hence the name), runs Adam in
> these units, and caps each step with a spectral trust region, so every iterate is a valid model.

<p align="center">
  <img src="assets/ohm_overview.png" width="100%" alt="Overview of Ohm: one step in four stages on a curved sheet (frame the gradient, Adam in resistance units, back to edge units, spectral trust region), and successive Ohm steps inside their local Dikin ellipsoids with the spectral guarantee">
</p>
<p><sub><b>Figure 1. Overview of Ohm.</b> The sheet sketches the Kirchhoff cone 𝒦 with its metric H. Top: one step of Ohm at wₜ. Step 1 divides the gradient gₜ by the effective resistances Rₜ, step 2 runs Adam in these resistance units, step 3 divides the Adam step uₜ by Rₜ once more, back to edge units, and step 4, the spectral trust region, caps the length of xₜ in the metric H(wₜ) at ρ, so that wₜ₊₁ stays in the local Dikin ellipsoid ℰₜ. On a tree Rₑ = 1/wₑ, and steps 1–3 keep Adam's moments of the log-weights. Bottom: every iterate gets its own ellipsoid from H(wₜ₊₁), and the ellipsoids shrink near the boundary of 𝒦, where effective resistances grow. Each new Laplacian is a spectral approximation of the previous one, so all iterates lie in 𝒦 for every step size and every gradient.</sub></p>

## 📌 At a Glance

| Question | Answer |
| :-- | :-- |
| **What&nbsp;does&nbsp;Ohm&nbsp;optimize?** | The signed edge weights $`w`$ of a graph Laplacian $`L(w)=\sum_e w_e\,b_eb_e^\top`$, under any differentiable objective. The model is valid only on the *Kirchhoff cone* $`\mathcal K=\{w : L(w)\succ 0 \text{ on } \mathbf 1^\perp\}`$, and how negative one weight may be depends on all the others. |
| **How&nbsp;does&nbsp;it&nbsp;work?** | **Ohm** runs Adam in units of each edge's effective resistance and caps every step with a spectral trust region. **Ohm-N** is Fisher scoring with the same trust region. |
| **What&nbsp;is&nbsp;guaranteed?** | Every iterate lies in $`\mathcal K`$, for every step size and every gradient, exact or stochastic. |
| **What&nbsp;does&nbsp;a&nbsp;step&nbsp;cost?** | One Cholesky factorization of the Laplacian, about as much as two Adam steps on the graphs of the paper. |
| **How&nbsp;do&nbsp;I&nbsp;check&nbsp;it?** | `python -m pytest tests -q` takes a few seconds on a CPU, and the result tables need no data and no GPU. |

## 🧩 Method

On a connected graph with $`n`$ nodes and $`m`$ edges, a Laplacian Gaussian graphical model has the density
$`p_w(z)\propto\exp(-\tfrac12 z^\top L(w)\,z)`$ on $`\mathbf 1^\perp`$. A positive weight couples two nodes
attractively and a negative weight repulsively, and with signed weights the model is valid exactly on the Kirchhoff
cone $`\mathcal K`$.

The cone has the barrier $`-\log\det(L(w)+\mathbf 1\mathbf 1^\top/n)`$, whose gradient is minus the vector of
**effective resistances** $`R_e(w)=b_e^\top L(w)^{+}b_e`$. Ohm therefore measures every edge in units of its effective
resistance, runs Adam in these units, and caps every step in the Hessian norm of the barrier, the *Kirchhoff metric*
$`\lVert x\rVert_w^2=x^\top H(w)\,x=\operatorname{tr}\bigl((L(w)^{+}L(x))^2\bigr)`$. From the gradient $`g_t`$ of
any objective, one step reads

```math
\begin{aligned}
\gamma_t &= g_t / R(w_t) && \text{gradient in resistance units}\\
m_t &= \beta_1 m_{t-1}+(1-\beta_1)\,\gamma_t, \qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)\,\gamma_t^2 && \text{Adam moments}\\
x_t &= -\eta_t\,\frac{\hat m_t}{R(w_t)\circ\bigl(\sqrt{\hat v_t}+\epsilon\bigr)} && \text{Adam step, back in edge units}\\
w_{t+1} &= w_t+\min\bigl(1,\,\rho/\lVert x_t\rVert_{w_t}\bigr)\,x_t && \text{spectral trust region}
\end{aligned}
```

with entrywise division, the bias-corrected moments $`\hat m_t`$ and $`\hat v_t`$ of Adam, and the trust radius
$`\rho=0.5`$ as the only new hyperparameter. The cap makes every step a spectral approximation,

```math
(1-\rho)\,L(w_t)\;\preceq\;L(w_{t+1})\;\preceq\;(1+\rho)\,L(w_t),
```

for every step size and every gradient, so the iterates never leave $`\mathcal K`$. On a tree, Ohm is exactly Adam on
log-weights; on graphs with cycles, it also represents negative weights and accounts for how the edges are coupled.
**Ohm-N** replaces the diagonal rescaling by the full Kirchhoff metric $`H(w)`$; for the likelihood it is Fisher
scoring with the same trust region and needs no line search.

**What the theory guarantees** (in exact arithmetic; the proofs are in the paper):

| Result | Statement |
| :-- | :-- |
| **Validity** | Every iterate lies in $`\mathcal K`$, for every step size and every gradient. |
| **Conditioning** | On two $`k`$-node cliques joined by a bridge, the condition number at the optimum is $`k^2/2`$ in log-weights, $`k`$ in resistance units and $`1`$ in the Kirchhoff metric. |
| **Dynamic&nbsp;range** | On a tree whose weights span a ratio $`r_w`$, sign descent needs $`\Omega(r_w/\varepsilon)`$ steps on raw weights and $`O(\log r_w/\varepsilon)`$ in resistance units. |
| **Stationarity** | $`\frac1T\sum_{t\le T}\mathbb E\,\lVert\nabla f(w_t)/R(w_t)\rVert_2^2=O(m\log T/\sqrt T)`$, the rate of Adam. |
| **Statistics** | The Fisher information of the Gaussian model is $`\tfrac12 H(w)`$, so the Kirchhoff metric measures distances in units of statistical accuracy. |
| **Fisher&nbsp;scoring** | For $`\rho\le 1/3`$, Ohm-N shortens at most $`6\,(f(w_0)-f(\hat w))/\rho^2`$ of its steps and then converges quadratically. |

## 📊 Main Results

**Every step size is safe.** We plant weights on sixteen graphs (two IEEE power grids with their real line
susceptances, and positive and signed weights on social networks, a grid, a nearest-neighbour graph, a complete graph
and a barbell) and run each Adam-type method at eleven step sizes from $`10^{-3}`$ to $`10^{2}`$. A run fails when an
iterate leaves $`\mathcal K`$ or the objective diverges, and it is accurate when its final suboptimality per node is
below $`10^{-6}`$.

| Method | Failed runs | Accurate runs |
|:--|--:|--:|
| Adam | 103 (59%) | 9 |
| Adam + clamping | 95 (54%) | 9 |
| Adam + backtracking | 0 (0%) | 30 |
| Adam on log-weights | 48 (27%) | 8 |
| **Ohm** | **0 (0%)** | **62** |

We found that Adam on raw weights fails in 103 of its 176 runs and Ohm in none. This is what the theory predicts: once
the step size exceeds the room $`1/R_e`$ of an edge, one Adam step can leave the cone, whereas every step of Ohm changes
the Laplacian by at most a factor $`1\pm\rho`$. Backtracking never fails either, but its halved steps shrink to the
room of the most constrained edge.

**Natural images need negative weights.** We fit Laplacian Gaussian graphical models to 16×16 grayscale patches, with
one weight per pair of pixels at distance at most 3, and report the test negative log-likelihood in nats per pixel
(lower is better) after 2000 iterations with exact gradients or 2000 epochs with minibatches of 4000 patches.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">Exact gradients</th>
      <th colspan="2" align="center">Minibatches</th>
    </tr>
    <tr>
      <th align="right">CIFAR-10</th>
      <th align="right">SVHN</th>
      <th align="right">CIFAR-10</th>
      <th align="right">SVHN</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Best nonnegative</td><td align="right">0.58</td><td align="right">0.26</td><td align="right">0.58</td><td align="right">0.26</td></tr>
    <tr><td>Adam</td><td align="right">0.33</td><td align="right">0.08</td><td align="right">0.31</td><td align="right">0.67<sup>†</sup></td></tr>
    <tr><td>Adam + backtracking</td><td align="right">0.32</td><td align="right">−0.35</td><td align="right">0.31</td><td align="right">−0.51</td></tr>
    <tr><td><b>Ohm</b></td><td align="right">0.31</td><td align="right">−0.51</td><td align="right"><b>0.30</b></td><td align="right">−0.60</td></tr>
    <tr><td><b>Ohm-N</b></td><td align="right"><b>0.30</b></td><td align="right"><b>−0.73</b></td><td align="right"><b>0.30</b></td><td align="right"><b>−0.73</b></td></tr>
  </tbody>
</table>

<sub>Best nonnegative: the better of Adam + clamping and Adam on log-weights. L-BFGS needs exact gradients and reaches
0.30 and −0.64. Bold: best in the column. †: every step size failed; the value before the failure.</sub>

On SVHN, the test NLL falls from 0.26 nats per pixel for the best nonnegative fit to −0.73 for Ohm-N. The learned
weights show why: pixels that share a side attract, while diagonal neighbours and pixels two apart repel. This is the
sign pattern of the thin-plate prior, which penalizes curvature rather than slope and cannot be written with
nonnegative weights. With minibatches, Adam on raw weights leaves the cone at every step size on SVHN, while Ohm
reaches the same fit at every step size, because its step guarantee holds for stochastic gradients too.

<details>
<summary><b>Final suboptimality on all sixteen planted models</b></summary>
<br>

<sub>(f⋆(w) − f⋆(w⋆))/n after 2000 iterations, each method at its best step size. The four Adam columns run on the raw
weights, clamp them at zero, backtrack into 𝒦, or run on the log-weights; Newton is damped Newton with backtracking
into 𝒦, a reference that needs exact gradients and the m × m Hessian. Bold: best in the row; 0: zero to machine
precision.</sub>

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Graph</th>
      <th colspan="4" align="center">Adam</th>
      <th rowspan="2" align="right">L-BFGS</th>
      <th rowspan="2" align="right">Newton</th>
      <th rowspan="2" align="right">Ohm</th>
      <th rowspan="2" align="right">Ohm-N</th>
    </tr>
    <tr>
      <th align="right">raw</th>
      <th align="right">clamp</th>
      <th align="right">backtrack</th>
      <th align="right">log <i>w</i></th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="9"><i>Real line susceptances</i></td></tr>
    <tr><td>IEEE 57-bus</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td></tr>
    <tr><td>IEEE 118-bus</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td></tr>
    <tr><td colspan="9"><i>Positive planted weights</i></td></tr>
    <tr><td>IEEE 300-bus</td><td align="right">6.4·10⁻²</td><td align="right">6.4·10⁻²</td><td align="right">8.6·10⁻⁵</td><td align="right">3.8·10⁻⁶</td><td align="right">7.4·10⁻²</td><td align="right"><b>0</b></td><td align="right">9.6·10⁻⁸</td><td align="right"><b>0</b></td></tr>
    <tr><td>Les Misérables</td><td align="right">2.7·10⁻²</td><td align="right">2.7·10⁻²</td><td align="right"><b>0</b></td><td align="right">4.6·10⁻⁶</td><td align="right">1.1·10⁻³</td><td align="right"><b>0</b></td><td align="right">3.1·10⁻⁸</td><td align="right"><b>0</b></td></tr>
    <tr><td>Karate club</td><td align="right">2.5·10⁻²</td><td align="right">2.5·10⁻²</td><td align="right"><b>0</b></td><td align="right">2.1·10⁻⁵</td><td align="right">1.8·10⁻⁴</td><td align="right"><b>0</b></td><td align="right">1.4·10⁻⁴</td><td align="right"><b>0</b></td></tr>
    <tr><td>Grid 20×20</td><td align="right">1.1·10⁻¹</td><td align="right">1.1·10⁻¹</td><td align="right">3.0·10⁻⁸</td><td align="right">1.2·10⁻⁵</td><td align="right">6.9·10⁻³</td><td align="right"><b>0</b></td><td align="right">1.3·10⁻⁵</td><td align="right"><b>0</b></td></tr>
    <tr><td>10-NN graph</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">3.0·10⁻⁶</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td></tr>
    <tr><td>K₃₀</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">1.9·10⁻⁶</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td></tr>
    <tr><td>Barbell 2×K₁₅</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">2.6·10⁻⁶</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">0</td></tr>
    <tr><td colspan="9"><i>Signed planted weights</i></td></tr>
    <tr><td>IEEE 300-bus</td><td align="right">6.5·10⁻²</td><td align="right">6.6·10⁻²</td><td align="right">6.2·10⁻⁵</td><td align="right">1.4·10⁻³</td><td align="right">7.5·10⁻²</td><td align="right"><b>0</b></td><td align="right">7.5·10⁻⁷</td><td align="right"><b>0</b></td></tr>
    <tr><td>Les Misérables</td><td align="right">2.9·10⁻²</td><td align="right">4.4·10⁻²</td><td align="right">2.3·10⁻⁶</td><td align="right">1.7·10⁻²</td><td align="right">1.4·10⁻³</td><td align="right"><b>0</b></td><td align="right">2.1·10⁻⁸</td><td align="right"><b>0</b></td></tr>
    <tr><td>Karate club</td><td align="right">2.5·10⁻²</td><td align="right">3.0·10⁻²</td><td align="right"><b>0</b></td><td align="right">6.7·10⁻³</td><td align="right">2.2·10⁻⁴</td><td align="right"><b>0</b></td><td align="right">1.5·10⁻⁴</td><td align="right"><b>0</b></td></tr>
    <tr><td>Grid 20×20</td><td align="right">1.2·10⁻¹</td><td align="right">7.4·10⁻²</td><td align="right">3.0·10⁻⁸</td><td align="right">4.8·10⁻³</td><td align="right">2.6·10⁻²</td><td align="right"><b>0</b></td><td align="right">4.6·10⁻⁵</td><td align="right"><b>0</b></td></tr>
    <tr><td>10-NN graph</td><td align="right">1.8·10⁰</td><td align="right">1.9·10⁻¹</td><td align="right">1.2·10⁻²</td><td align="right">1.7·10⁻¹</td><td align="right">2.5·10⁻²</td><td align="right"><b>0</b></td><td align="right">3.1·10⁻²</td><td align="right"><b>0</b></td></tr>
    <tr><td>K₃₀</td><td align="right">3.7·10⁰</td><td align="right">7.8·10⁻¹</td><td align="right">1.8·10⁻¹</td><td align="right">7.8·10⁻¹</td><td align="right">1.1·10⁻²</td><td align="right"><b>0</b></td><td align="right">2.0·10⁻¹</td><td align="right"><b>0</b></td></tr>
    <tr><td>Barbell 2×K₁₅</td><td align="right">2.6·10⁻³</td><td align="right">6.3·10⁻²</td><td align="right">1.5·10⁻⁸</td><td align="right">6.3·10⁻²</td><td align="right"><b>0</b></td><td align="right"><b>0</b></td><td align="right">7.2·10⁻⁷</td><td align="right"><b>0</b></td></tr>
  </tbody>
</table>

</details>

<details>
<summary><b>Test NLL of every image-patch model</b></summary>
<br>

<sub>Patches: patch size and the largest distance r between two pixels joined by an edge. The Adam columns run on
the raw weights or backtrack into 𝒦, and nonnegative is the better of Adam + clamping and Adam on log-weights.
L-BFGS runs only with exact gradients, since its line search needs exact objective values. Bold: best in the row; †:
every step size failed, the value before the failure.</sub>

**Exact gradients, 2000 iterations**

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Data</th>
      <th rowspan="2" align="left">Patches</th>
      <th colspan="3" align="center">Adam</th>
      <th rowspan="2" align="right">L-BFGS</th>
      <th rowspan="2" align="right">Ohm</th>
      <th rowspan="2" align="right">Ohm-N</th>
    </tr>
    <tr>
      <th align="right">nonnegative</th>
      <th align="right">raw</th>
      <th align="right">backtrack</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>CIFAR-10</td><td>16×16, <i>r</i> = 2</td><td align="right">0.579</td><td align="right">0.361</td><td align="right">0.360</td><td align="right">0.360</td><td align="right">0.360</td><td align="right">0.360</td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.579</td><td align="right">0.334</td><td align="right">0.317</td><td align="right"><b>0.304</b></td><td align="right">0.307</td><td align="right"><b>0.304</b></td></tr>
    <tr><td></td><td>32×32, <i>r</i> = 2</td><td align="right">0.363</td><td align="right">0.130</td><td align="right"><b>0.120</b></td><td align="right"><b>0.120</b></td><td align="right"><b>0.120</b></td><td align="right"><b>0.120</b></td></tr>
    <tr><td>SVHN</td><td>16×16, <i>r</i> = 2</td><td align="right">0.258</td><td align="right">−0.228</td><td align="right">−0.327</td><td align="right"><b>−0.416</b></td><td align="right">−0.389</td><td align="right"><b>−0.415</b></td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.258</td><td align="right">0.079</td><td align="right">−0.351</td><td align="right">−0.638</td><td align="right">−0.515</td><td align="right"><b>−0.731</b></td></tr>
    <tr><td></td><td>32×32, <i>r</i> = 2</td><td align="right">0.018</td><td align="right">−0.218</td><td align="right">−0.522</td><td align="right">−0.683</td><td align="right">−0.599</td><td align="right"><b>−0.686</b></td></tr>
    <tr><td>Fashion-MNIST</td><td>16×16, <i>r</i> = 2</td><td align="right">0.674</td><td align="right">0.559</td><td align="right">0.559</td><td align="right">0.559</td><td align="right">0.559</td><td align="right">0.559</td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.674</td><td align="right">0.548</td><td align="right">0.548</td><td align="right">0.548</td><td align="right">0.548</td><td align="right">0.548</td></tr>
  </tbody>
</table>

**Minibatches of 4000 patches, 2000 epochs**

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Data</th>
      <th rowspan="2" align="left">Patches</th>
      <th colspan="3" align="center">Adam</th>
      <th rowspan="2" align="right">Ohm</th>
      <th rowspan="2" align="right">Ohm-N</th>
    </tr>
    <tr>
      <th align="right">nonnegative</th>
      <th align="right">raw</th>
      <th align="right">backtrack</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>CIFAR-10</td><td>16×16, <i>r</i> = 2</td><td align="right">0.579</td><td align="right">0.360</td><td align="right">0.360</td><td align="right">0.360</td><td align="right">0.360</td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.579</td><td align="right">0.306</td><td align="right">0.306</td><td align="right"><b>0.304</b></td><td align="right"><b>0.304</b></td></tr>
    <tr><td>SVHN</td><td>16×16, <i>r</i> = 2</td><td align="right">0.258</td><td align="right">−0.078<sup>†</sup></td><td align="right">−0.399</td><td align="right">−0.411</td><td align="right"><b>−0.415</b></td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.258</td><td align="right">0.665<sup>†</sup></td><td align="right">−0.511</td><td align="right">−0.602</td><td align="right"><b>−0.731</b></td></tr>
    <tr><td>Fashion-MNIST</td><td>16×16, <i>r</i> = 2</td><td align="right">0.674</td><td align="right">0.559</td><td align="right">0.559</td><td align="right">0.559</td><td align="right">0.559</td></tr>
    <tr><td></td><td>16×16, <i>r</i> = 3</td><td align="right">0.674</td><td align="right">0.548</td><td align="right">0.548</td><td align="right">0.548</td><td align="right">0.548</td></tr>
  </tbody>
</table>

</details>

`python scripts/summarize_results.py --markdown` prints all of these tables from the run records in [`results/`](results).

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_kirchhoff.git
cd manifold_kirchhoff

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .                       # the optimizer: torch, numpy and scipy
python -m pip install -e ".[experiments,dev]"    # experiments, tables and tests
```

## 🚀 Quick Start

Fit a Gaussian graphical model with signed weights to samples on an 8×8 pixel grid:

```python
import torch
from ohm import GraphOps, Ohm, pixel_graph, edge_energies, gff_nll, in_cone

# 4000 samples of a smooth random field on an 8 x 8 grid; in practice, image patches
Z = torch.randn(4000, 8, 8, dtype=torch.float64).cumsum(1).cumsum(2).reshape(4000, 64)
Z = Z - Z.mean(1, keepdim=True)

n, src, dst = pixel_graph(8, radius=2)    # one edge per pair of pixels at distance at most 2
ops = GraphOps(src, dst, n)
e = edge_energies(ops, Z)                 # mean squared difference across every edge

w = torch.ones(ops.m, dtype=torch.float64, requires_grad=True)
opt = Ohm(ops, w, lr=1.0)                 # trust radius rho = 0.5 by default
for t in range(2000):
    loss = gff_nll(ops, w, e)             # negative log-likelihood per sample
    g, = torch.autograd.grad(loss, w)
    opt.step(g)                           # w stays in the Kirchhoff cone at every step size

neg = int((w < 0).sum())
print(f"NLL {loss.item():.3f}, {neg} of {ops.m} weights negative, valid: {in_cone(ops, w)}")
```

This runs in a few seconds on a laptop CPU. About half of the weights end negative, and every iterate is a valid model.
The other optimizers of the paper share this interface: `OhmN` (Fisher scoring with a trust region), `EdgeAdam`
(Adam on raw weights, with `mode='free'`, `'backtrack'` or `'clamp'`), `LogAdam`, `LBFGSCone` and `DampedNewton`;
`make_edge_optimizer(name, ops, w, lr)` builds each of them under the name used by the experiment scripts (see
`METHODS`).

## 🧪 Reproducing the Paper

**Tables.** The table scripts read the compact run records in `results/`, need no data and no GPU, and write to
`analysis/output/`:

```bash
for f in analysis/make_*.py; do python "$f"; done   # LaTeX rows of every table of the paper
python scripts/verify_theory.py                     # numerical checks of the theory
python scripts/summarize_results.py                 # every result table, as text
```

| In the paper | Scripts |
| :-- | :-- |
| Result&nbsp;tables&nbsp;and&nbsp;numbers&nbsp;in&nbsp;the&nbsp;text | `analysis/make_results_tex.py`, `analysis/make_gff_main.py`, `analysis/make_minibatch_tex.py`, `analysis/make_ablation.py` |
| Checks&nbsp;of&nbsp;the&nbsp;theory | `analysis/make_appendix_tables.py`, `scripts/verify_theory.py` |
| Mechanism&nbsp;checks | `analysis/mechanism.py` (barbells, dynamic range, trust region) |
| Time&nbsp;per&nbsp;step | `experiments/bench_cost.py` |

**Experiments.** To rerun the experiments themselves:

```bash
# 1. CIFAR-10, SVHN, Fashion-MNIST and the MATPOWER power grids, into data/
python experiments/download_data.py

# 2. the job lists of the three experiments, in runs/
python experiments/make_jobs.py all

# 3. 4 jobs per GPU and 32 CPU jobs at a time; finished jobs are skipped on a restart
python experiments/jobqueue.py runs/jobs_teacher.txt 4 32
python experiments/jobqueue.py runs/jobs_gff.txt 4 32
python experiments/jobqueue.py runs/jobs_minibatch.txt 4 32

# 4. compact records of the raw runs, in results/
python scripts/collect_results.py
```

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check that

- signed examples are classified correctly as inside or outside the cone;
- the gradient of the barrier is $`-R`$ and its Hessian is the Kirchhoff metric;
- every step of Ohm satisfies the spectral bound above, even for very large step sizes;
- on a tree, Ohm is exactly Adam on log-weights;
- maximum likelihood matches every effective resistance to its edge energy;
- every method of the paper takes a step, and the experiment script runs end to end.

## 📁 Repository Structure

```text
.
├── src/ohm/            # the package
│   ├── optim.py        #   Ohm, Ohm-N and every baseline of the paper
│   ├── graphops.py     #   graph operations, one Cholesky factorization per step
│   ├── functional.py   #   resistances, transfer currents, Kirchhoff metric, likelihood
│   └── graphs.py       #   pixel graphs
├── experiments/        # planted models, image patches, cost benchmark, job queue
├── results/            # compact records of every run and every check of the paper
├── analysis/           # scripts of every table of the paper; output in analysis/output/
├── scripts/            # collecting the runs, result tables, checks of the theory
├── tests/              # geometry, step guarantee, trees, likelihood, every baseline
├── assets/             # the overview figure of this README
├── data/               # DATA_INSTRUCTIONS.md: where to get the datasets
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

Datasets, raw run folders and caches are not tracked; see [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md).

## 📝 Citation

```bibtex
@misc{ohm2027,
  title  = {Ohm: Stable Adaptive Optimization of Signed Graph Laplacians},
  author = {Anonymous},
  year   = {2027},
  note   = {Submitted to the International Conference on Machine Learning (ICML)}
}
```

## 📜 License

Released under the [MIT License](LICENSE).
