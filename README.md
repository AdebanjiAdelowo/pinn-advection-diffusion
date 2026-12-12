# PINN for the 1D Advection-Diffusion Equation

[![Scientific CI](https://github.com/AdebanjiAdelowo/pinn-advection-diffusion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdebanjiAdelowo/pinn-advection-diffusion/actions/workflows/ci.yml)

A controlled study of how a Physics-Informed Neural Network (PINN) is formulated and trained, on a periodic problem with a known exact solution. It asks two questions:

1. What changes when the periodic boundary loss enforces $u_x(0,t) = u_x(1,t)$ as well as $u(0,t) = u(1,t)$?
2. How much of the final error comes from the formulation, and how much from initialisation and optimisation?

The networks are written in PyTorch and checked against the exact solution, two classical solvers and an independent DeepXDE implementation.

## Main findings

- **The derivative condition does what it should.** Adding it reduces the derivative mismatch at the boundary by 7 to 38 times, in every seed.
- **It does not by itself make the solution more accurate.** At the fixed budget of 15 000 iterations the error of $u$ is lower for two seeds and higher for three, and the PDE residual is higher in all five.
- **Initialisation has a large effect.** Changing only the weight initialisation lowers the mean error of the corrected formulation from 7.7e-3 to 3.4e-3 over 20 seeds, and accounts for most of the difference from DeepXDE.
- **A classical solver is the right tool for this equation.** Crank-Nicolson is about 60 times more accurate than the PINN and runs in milliseconds.

## Problem

$$u_t + c\,u_x = \nu\,u_{xx}, \quad x \in [0,1],\; t \in [0, T], \qquad c = 1,\; \nu = 0.05,\; T = 0.5$$

with $u(x,0) = \sin(2\pi x)$ and periodic boundary conditions $u(0,t) = u(1,t)$ and $u_x(0,t) = u_x(1,t)$. The exact solution is a decaying travelling wave:

$$u(x,t) = e^{-\nu(2\pi)^2 t}\,\sin\!\bigl(2\pi(x - ct)\bigr)$$

## Method

The network is trained on the equation itself, without solution data inside the domain. The loss adds the PDE residual, the initial condition and the periodic boundary conditions, all with weight 1:

$$\mathcal{L} = \underbrace{\frac{1}{N_r}\sum_i r(x_i,t_i)^2}_{\text{PDE residual}} + \underbrace{\frac{1}{N_0}\sum_j (u_\theta(x_j,0) - \sin(2\pi x_j))^2}_{\text{IC loss}} + \underbrace{\frac{1}{N_b}\sum_k (u_\theta(0,t_k) - u_\theta(1,t_k))^2}_{\text{BC loss, value}} + \underbrace{\frac{1}{N_b}\sum_k (u_{\theta,x}(0,t_k) - u_{\theta,x}(1,t_k))^2}_{\text{BC loss, derivative}}$$

where $r = u_t + c\,u_x - \nu\,u_{xx}$ and all derivatives come from automatic differentiation.

The PDE is second order in $x$, so the periodic problem needs two boundary conditions, on the value and on the derivative. (Given $u$ periodic, $u_x$ periodic is equivalent to periodicity of the total flux $c\,u - \nu\,u_x$, since $\nu > 0$.) Two formulations are compared:

| | Periodic boundary loss | Selected by |
|---|---|---|
| **A** | value term only | `python pinn.py --bc value`, `train(derivative_bc=False)` |
| **B** (default) | value term + derivative term | `python pinn.py`, `train(derivative_bc=True)` |

A is the formulation this project started from. B states the second-order periodic problem completely, which is why it is the default; it was not chosen for accuracy. For a given seed the two share the same initialisation, training points, optimiser and schedule, so the derivative term is the only difference.

One training iteration of `train` in `pinn.py`, where the dashed term is used by B only:

```mermaid
flowchart LR
    subgraph PTS["Points resampled each iteration"]
        R["2000 collocation (x, t)"]
        I["200 initial points (x, 0)"]
        B["100 boundary times t"]
    end
    NET["u_θ(x, t)<br/>MLP 2 → 4 × 64 tanh → 1"]
    R --> NET
    I --> NET
    B --> NET
    NET --> AD["autograd<br/>u_t, u_x, u_xx"]
    AD --> LR["PDE loss<br/>mean (u_t + c u_x − ν u_xx)²"]
    NET --> LI["IC loss<br/>mean (u_θ(x, 0) − sin 2πx)²"]
    NET --> LBU["BC value loss<br/>mean (u_θ(0, t) − u_θ(1, t))²"]
    AD -.B only.-> LBX["BC derivative loss<br/>mean (u_x(0, t) − u_x(1, t))²"]
    LR --> SUM["total loss, unit weights"]
    LI --> SUM
    LBU --> SUM
    LBX -.-> SUM
    SUM --> OPT["Adam, lr 10⁻³<br/>halved every 5000 iterations"]
    OPT -->|update θ| NET
```

| Setting | Value |
|---|---|
| Network | input $(x,t)$, 4 hidden layers of width 64, tanh, scalar output $u$ |
| Optimiser | Adam, learning rate $10^{-3}$, halved every 5000 iterations |
| Points per iteration | 2000 PDE, 200 initial, 100 boundary pairs, all redrawn |
| Budget | 15 000 iterations |
| Seeds | 42, 0, 1, 2, 3 for A against B; 4 to 18 added for the DeepXDE comparison |

## Results

Every metric is computed after training by `diagnostics.py`, independently of the training loss. The relative $L^2$ error is taken over a 300 × 150 space-time grid. Values are mean ± sample standard deviation over the seeds. All results were computed on CPU.

### Effect of the derivative condition

The seeds, budget and unit loss weights were fixed in advance, with no tuning. Data: [results/ab_results.csv](results/ab_results.csv).

| Metric | A: value only | B: value + derivative |
|---|---|---|
| RMS of $u_x(0,t) - u_x(1,t)$ | 1.31e-1 ± 3.8e-2 | 9.2e-3 ± 5.6e-3 |
| Relative $L^2$ error of $u$ | 5.64e-3 ± 0.46e-3 | 6.76e-3 ± 4.07e-3 |
| PDE residual, RMS on fixed grid | 3.9e-3 ± 0.9e-3 | 1.05e-2 ± 0.2e-2 |
| Initial-condition error, RMS | 3.3e-3 ± 0.5e-3 | 5.9e-3 ± 1.8e-3 |
| RMS of $u(0,t) - u(1,t)$ | 4.1e-3 ± 1.1e-3 | 3.7e-3 ± 1.1e-3 |

Without the derivative term, the mismatch in $u_x$ is 2 to 6 % of the RMS of the exact $u_x$. B removes most of it. The price is a PDE residual 1.9 to 3.4 times higher and a much wider spread of errors between seeds (2.3 to 12.8 × 10⁻³, against 5.1 to 6.2 × 10⁻³ for A).

![Boundary mismatch, seed 42](results/periodicity_mismatch.png)

![Error and derivative mismatch of A and B, paired by seed](results/ab_seeds.png)

The figure below shows the solution and error of formulation A, with relative $L^2$ error **5.140 × 10⁻³** for seed 42:

![PINN result, formulation A, seed 42](pinn_result.png)

### Effect of a longer budget

B's PDE loss was still falling at 15 000 iterations, so both formulations were also trained for 30 000. This was decided after seeing the first result, so it is a diagnostic rather than a second benchmark. Data: [results/ab_results_30000epochs.csv](results/ab_results_30000epochs.csv).

| Metric | A, 30 000 | B, 30 000 |
|---|---|---|
| RMS of $u_x(0,t) - u_x(1,t)$ | 1.06e-1 ± 3.8e-2 | 4.0e-3 ± 1.0e-3 |
| Relative $L^2$ error of $u$ | 4.75e-3 ± 1.8e-3 | 2.18e-3 ± 0.70e-3 |
| PDE residual, RMS on fixed grid | 2.7e-3 ± 1.0e-3 | 6.7e-3 ± 0.5e-3 |

B is now lower than A for four seeds and tied for one, while A's derivative mismatch remains. This suggests that B needs more optimisation than A, and that its weak result at 15 000 iterations is a training effect rather than a flaw in the formulation. Convergence was not shown for either.

### Comparison with classical solvers and DeepXDE

| Method | Relative $L^2$ error of $u$ | CPU time |
|---|---|---|
| Fourier spectral, 64 modes | 3.2e-16 | 0.035 s |
| Crank-Nicolson finite differences, 299 nodes | 1.1e-4 | 0.003 s |
| PINN, this repository, formulation B, 20 seeds | 7.68e-3 ± 4.80e-3 | about 160 s per run |
| PINN, DeepXDE 1.15.1, formulation B, 20 seeds | 3.47e-3 ± 2.54e-3 | about 185 s per run |

The Crank-Nicolson solver shows its expected second-order convergence. The Fourier solution is exact to round-off because the initial condition is a single mode, so it serves as a reference.

The DeepXDE implementation uses the same loss terms, network size, optimiser, budget and point counts, but Glorot initialisation, a PDE residual that also covers the initial and boundary points, and different random streams. Switching on the first two in this repository's code shows what they contribute:

| Formulation B, 20 seeds | Relative $L^2$ error of $u$ | Geometric mean |
|---|---|---|
| this repository, default initialisation | 7.68e-3 ± 4.80e-3 | 6.5e-3 |
| this repository, Glorot initialisation | 3.40e-3 ± 2.82e-3 | 2.7e-3 |
| this repository, Glorot + PDE residual at initial and boundary points | 3.18e-3 ± 2.17e-3 | 2.7e-3 |
| DeepXDE | 3.47e-3 ± 2.54e-3 | 2.9e-3 |

Glorot initialisation lowers the error in 15 of 20 seeds, by a factor of about 2.4 on average. With both changes, no difference from DeepXDE is detected: on the 15 seeds reserved for this test, the ratio of geometric mean errors (this repository / DeepXDE) is 0.73, with a 95 % interval of 0.48 to 1.09. An earlier comparison on five seeds had suggested an unexplained advantage for DeepXDE; those five DeepXDE runs were unusually accurate.

Setup, convergence study and per-seed results: [docs/CLASSICAL_AND_DEEPXDE_COMPARISON.md](docs/CLASSICAL_AND_DEEPXDE_COMPARISON.md).

## Limitations

- The study covers one linear PDE with one smooth, low-frequency initial condition, one network size and untuned loss weights. It says nothing about sharper solutions, other coefficients, or the inverse and high-dimensional problems where PINNs are more often used.
- The boundary conditions are soft constraints: every run keeps a small mismatch in $u$ between the two ends (RMS 0.8 × 10⁻³ to 5.3 × 10⁻³ for A and B).
- The ranking of A and B depends on the training budget, and only two budgets were run.
- Why the derivative term raises the PDE residual is only partly explained. Initialisation accounts for part of it; loss weighting was not studied.

## Usage

The committed results use Python 3.12, torch 2.11.0 and numpy 2.0.0, pinned in `uv.lock`. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python pinn.py              # formulation B
uv run python pinn.py --bc value   # formulation A
```

Without uv, `pip install -r requirements.txt` installs compatible, unpinned versions.

Reproduce the A/B comparison and its figures (about 25 minutes on a laptop CPU):

```bash
uv run python run_ab.py --seeds 42 0 1 2 3
uv run python plot_ab.py --run-dir results/<run-id>
```

Run the classical solvers (seconds), the DeepXDE comparison (about 16 minutes) and the initialisation and residual-point test (about 45 minutes):

```bash
uv run python run_classical.py
uv run python run_ablation.py --seeds 42 0 1 2 3
uv sync --group deepxde
DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds 42 0 1 2 3
```

Each execution writes to a new directory `results/<run-id>/` with its metrics, checkpoints and environment. The committed result files are never overwritten.

### Devices

The training scripts for the A/B comparison take `--device cpu|mps|cuda|auto`; CPU is the default. Initial weights and training points are always drawn on CPU, so they are the same on every device, and trained networks differ only through accumulated floating-point round-off. [REMOTE_GPU.md](REMOTE_GPU.md) covers running on Google Colab and Kaggle and reports results measured on a Tesla T4, with the data in [cuda_results/](cuda_results/).

### Tests

```bash
uv run python -m pytest tests -q
```

The suite runs on CPU without network access. It checks the loss terms and diagnostics against the exact solution, the convergence order of the classical solver, the DeepXDE setup, and that fixed seeds give the same training points on every device.

## Repository layout

| Path | Content |
|---|---|
| `pinn.py` | network, loss and training loop |
| `diagnostics.py` | metrics computed after training |
| `run_ab.py`, `plot_ab.py` | comparison of formulations A and B, and its figures |
| `run_ablation.py`, `analyze_seeds.py` | effect of initialisation and residual points, and the 20-seed analysis |
| `classical_baselines.py`, `fourier_reference.py`, `run_classical.py` | classical solvers |
| `deepxde_comparison.py`, `run_deepxde.py` | DeepXDE implementation |
| `results/` | committed results and figures |
| `docs/` | comparison with other solvers, and [reproduction checks](docs/PERIODIC_BC_EVIDENCE.md) |
