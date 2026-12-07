# PINN for the 1D Advection-Diffusion Equation

[![Scientific CI](https://github.com/AdebanjiAdelowo/pinn-advection-diffusion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdebanjiAdelowo/pinn-advection-diffusion/actions/workflows/ci.yml)

A Physics-Informed Neural Network (PINN) implemented in PyTorch for the 1D advection-diffusion PDE:

$$u_t + c\,u_x = \nu\,u_{xx}, \quad x \in [0,1],\; t \in [0, T], \qquad c = 1,\; \nu = 0.05,\; T = 0.5$$

with initial condition $u(x,0) = \sin(2\pi x)$ and periodic boundary conditions $u(0,t) = u(1,t)$ and $u_x(0,t) = u_x(1,t)$.

The exact solution is:

$$u(x,t) = e^{-\nu(2\pi)^2 t}\,\sin\!\bigl(2\pi(x - ct)\bigr)$$


## Project overview

Physics-Informed Neural Networks (PINNs) train a neural network to satisfy a differential equation rather than relying only on labelled solution data. This small project uses a one-dimensional advection-diffusion equation with a known exact solution so that the method can be checked quantitatively rather than judged only from a visually plausible curve.

The network is trained using the PDE residual, the initial condition and periodic boundary conditions. The repository keeps both the original boundary formulation and a corrected formulation that enforces periodicity of both the solution and its spatial derivative, as required for the intended second-order periodic problem.

The project is best viewed as a controlled PINN study, not as evidence that a PINN is preferable to a classical solver for this simple linear PDE. The two formulations are compared below over five paired seeds with identical training budgets, and against a Crank-Nicolson finite-difference solver, a Fourier spectral solution and an independent DeepXDE implementation.

## Scientific status at a glance

> This summary reflects the evidence in the repository, checked and reproduced in December 2026 ([evidence](docs/PERIODIC_BC_EVIDENCE.md)). Historical numerical results remain documented below for provenance.

| | |
|---|---|
| **Current status** | **STRONG TO DISCUSS WITH QUALIFICATIONS**: a controlled study of PINN formulation and training, not a comparison with classical solvers |
| **Problem** | PINN solution of a periodic 1D advection-diffusion equation with an exact solution |
| **Methods** | PyTorch automatic differentiation with PDE, initial-condition and periodic boundary losses |
| **Verified so far** | Exact PDE/IC traces and the need for both value and derivative periodicity for the intended second-order spatial problem; the five-seed, 15 000-epoch A/B results reproduce bit for bit from the current code on CPU ([evidence](docs/PERIODIC_BC_EVIDENCE.md)) |
| **Current finding** | Corrected formulation B is mathematically complete; a fixed training budget does not guarantee lower global error than historical value-only formulation A |
| **Classical and DeepXDE comparison** | Crank-Nicolson reaches 1.1e-4 relative L2 error in milliseconds, about 60 times lower than the PINN; an independent DeepXDE implementation of B reaches 1.8e-3 at the same budget ([details](docs/CLASSICAL_AND_DEEPXDE_COMPARISON.md)) |

## Approach

The PDE residual, initial condition loss, and boundary condition loss are enforced simultaneously during training via automatic differentiation (no labelled interior data required):

$$\mathcal{L} = \underbrace{\frac{1}{N_r}\sum_i r(x_i,t_i)^2}_{\text{PDE residual}} + \underbrace{\frac{1}{N_0}\sum_j (u_\theta(x_j,0) - \sin(2\pi x_j))^2}_{\text{IC loss}} + \underbrace{\frac{1}{N_b}\sum_k (u_\theta(0,t_k) - u_\theta(1,t_k))^2}_{\text{BC loss, value}} + \underbrace{\frac{1}{N_b}\sum_k (u_{\theta,x}(0,t_k) - u_{\theta,x}(1,t_k))^2}_{\text{BC loss, derivative}}$$

where $r = u_t + c\,u_x - \nu\,u_{xx}$ and $u_{\theta,x}$ are computed by automatic differentiation through the network. All four terms have weight 1.

The PDE is second order in $x$, so the periodic problem needs two conditions at the boundary, value and derivative continuity. (Given $u$ periodic, $u_x$ periodic is equivalent to periodicity of the total flux $c\,u - \nu\,u_x$, since $\nu > 0$.)

Two formulations are kept in the code:

| | Periodic boundary loss | Selected by |
|---|---|---|
| **A** (original) | value term only | `python pinn.py --bc value`, `train(derivative_bc=False)` |
| **B** (corrected) | value term + derivative term | `python pinn.py` (default), `train(derivative_bc=True)` |

The first version of this repository used A. B adds the derivative term and changes nothing else: same network, initialisation, sampling, optimiser, schedule, iterations and loss weights for a given seed.

B is the default because it states the intended periodic second-order spatial problem correctly, not because it is more accurate (see the results below). A remains available for reproducing the historical experiment.

One training iteration of `train` in `pinn.py`. All points are resampled uniformly at every
iteration; the dashed term is the only difference between A and B:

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

## Architecture

- Fully connected network: input $(x,t)$ → 4 hidden layers (width 64, tanh) → scalar $u$
- Trained with Adam (15 000 iterations, learning rate $10^{-3}$, step decay)
- 2000 PDE collocation points, 200 IC points, 100 BC points per batch (resampled every iteration)

## Results

All numbers below are from `results/` and were computed after training by `diagnostics.py`, independently of the training loss. The relative $L^2$ error is over a 300 × 150 space-time grid. Mean ± sample standard deviation over five seeds (42, 0, 1, 2, 3), with A and B paired on seed.

### Historical formulation A (value periodicity only)

Relative $L^2$ error **5.140 × 10⁻³** for seed 42, the originally reported ~5 × 10⁻³. A from-scratch 15 000-epoch retrain of the original code (CPU, 136 s) reproduced this value and regenerated `pinn_result.png` byte for byte. A later retrain with the current code (December 2026, matplotlib 3.11.2) again gives 5.140 × 10⁻³ and the same error field, but the PNG bytes differ because of text and layout rendering. Over the five seeds at 15 000 epochs, relative $L^2$ is 5.64 × 10⁻³ ± 0.46 × 10⁻³ (range 5.1 to 6.2 × 10⁻³) and the RMS derivative mismatch $u_x(0,t) - u_x(1,t)$ is 0.131. This is a correct measurement of the value-only formulation; what it did not measure was the derivative condition.

![PINN result, formulation A, seed 42](pinn_result.png)

### Corrected formulation B at the fixed 15 000-epoch budget (primary controlled comparison)

The comparison was fixed in advance: five seeds, 15 000 epochs, unit loss weights, no tuning. Data: `results/ab_results.json`, `results/ab_results.csv`.

| Metric | A: value only | B: value + derivative |
|---|---|---|
| RMS of $u_x(0,t) - u_x(1,t)$ | 1.31e-1 ± 3.8e-2 | 9.2e-3 ± 5.6e-3 |
| Relative $L^2$ error of $u$ | 5.64e-3 ± 0.46e-3 | 6.76e-3 ± 4.07e-3 |
| PDE residual, RMS on fixed grid | 3.9e-3 ± 0.9e-3 | 1.05e-2 ± 0.2e-2 |
| Initial-condition error, RMS | 3.3e-3 ± 0.5e-3 | 5.9e-3 ± 1.8e-3 |
| RMS of $u(0,t) - u(1,t)$ | 4.1e-3 ± 1.1e-3 | 3.7e-3 ± 1.1e-3 |
| Runtime per run (sequential, CPU) | 148 s | 164 s |

- The derivative mismatch falls in every seed, by 7 to 38 ×. The value-only mismatch is 2 to 6 % of the RMS of the exact $u_x$ (float32 round-off level of the exact solution: about 7 × 10⁻⁷).
- There is no reliable improvement in global $L^2$ accuracy. B is lower than A for two seeds (42, 0) and higher for three (1, 2, 3), and its spread is much larger (2.3 to 12.8 × 10⁻³ against 5.1 to 6.2 × 10⁻³).
- The PDE residual is higher for B (1.05 × 10⁻² against 3.9 × 10⁻³, 2.7 times; per seed 1.9 to 3.4 times) and so is the initial-condition error.
- B costs about 11 % more time per run.

![Boundary mismatch, seed 42](results/periodicity_mismatch.png)

![Paired seeds](results/ab_seeds.png)

### Post-hoc 30 000-epoch diagnostic (not the primary comparison)

B's PDE loss was still decreasing at 15 000 epochs, so after seeing the primary result the same code and schedule were rerun with only the epoch count doubled. This was decided after the fact, on five seeds, and is a diagnostic of the optimisation budget, not a benchmark. Data: `results/ab_results_30000epochs.json`, `results/ab_results_30000epochs.csv`. Runtimes in that file are not comparable with the 15 000-epoch file because the A and B runs shared the CPU. All ten runs reproduce bit for bit from the current code on CPU ([evidence](docs/PERIODIC_BC_EVIDENCE.md)).

| Metric | A, 30 000 epochs | B, 30 000 epochs |
|---|---|---|
| RMS of $u_x(0,t) - u_x(1,t)$ | 1.06e-1 ± 3.8e-2 | 4.0e-3 ± 1.0e-3 |
| Relative $L^2$ error of $u$ | 4.75e-3 ± 1.8e-3 | 2.18e-3 ± 0.70e-3 |
| PDE residual, RMS on fixed grid | 2.7e-3 ± 1.0e-3 | 6.7e-3 ± 0.5e-3 |

This suggests that B benefits from additional optimisation budget: B is lower than A for four seeds and tied for one (paired differences −1.4, −5.2, −3.7, −2.7, −0.02 × 10⁻³), and the value-only derivative mismatch is not removed by the extra training. It does not establish convergence or a general accuracy improvement, and the 30 000-epoch $L^2$ values are not the reported result of this project.

### Interpretation

The corrected loss enforces the intended periodic derivative condition and reduces the corresponding boundary mismatch substantially and consistently. At the original fixed training budget, this mathematical correction does not translate into a reliable improvement in global $L^2$ accuracy and increases the measured PDE residual, indicating an unresolved optimisation and loss-balancing trade-off.

### Comparison with a classical solver and with DeepXDE

All errors are on the same 300 × 150 grid, against the exact solution. Details, the convergence study and the setup of each method: [docs/CLASSICAL_AND_DEEPXDE_COMPARISON.md](docs/CLASSICAL_AND_DEEPXDE_COMPARISON.md).

| Method | Relative $L^2$ error of $u$ | CPU time |
|---|---|---|
| Fourier spectral, 64 modes | 3.2e-16 | 0.035 s |
| Crank-Nicolson finite differences, 299 nodes (second order, verified) | 1.1e-4 | 0.003 s |
| PINN, this repository, formulation B, 15 000 epochs, 5 seeds | 6.76e-3 ± 4.07e-3 | about 160 s per run |
| PINN, DeepXDE 1.15.1, formulation B, 15 000 iterations, 5 seeds | 1.77e-3 ± 0.43e-3 | about 185 s per run |

For this linear periodic problem the classical methods are far more accurate and several orders of magnitude cheaper; the PINN results are of interest for what they show about formulation and training, not as a competing solver. The DeepXDE implementation uses the same loss terms, network size, optimiser, schedule, budget and point counts, redrawn every iteration, but a different initialisation (Glorot normal), a PDE residual that also covers the initial and boundary points, and different random streams. It trains formulation B to a lower error and PDE residual than this repository's implementation, which supports reading B's weak 15 000-epoch result as an optimisation issue rather than a flaw of the corrected formulation. A one-factor-at-a-time test (same batches, paired by seed) shows that the initialisation is the main factor: with Glorot initialisation alone, B's PDE residual, initial-condition error and relative error of $u_x$ fall in every seed and its mean error of $u$ halves (6.76e-3 to 3.04e-3), though not in every seed. Together the two differences close about half of the gap to DeepXDE; the rest is not attributed.

## Limitations

- One PDE, one smooth low-frequency initial condition, one network size, unit loss weights that were not tuned, and five seeds. Nothing here says how the two formulations compare for sharper solutions or other coefficients.
- The boundary conditions are soft constraints. In every run of either formulation the RMS value mismatch is between 0.8 × 10⁻³ and 5.3 × 10⁻³.
- The comparison of $L^2$ errors depends on the training budget, and only two budgets were run. Convergence was not demonstrated.
- B's higher PDE residual is unexplained. Loss weighting and optimisation of the additional term are possible subjects for future work; no weights were tuned here.
- The earlier statement in this README that omitting the derivative term was empirically inconsequential was not backed by a derivative-mismatch measurement. The diagnostics above show a mismatch of a few percent of the exact $u_x$ scale, although the reported $L^2$ error of $u$ was small.

## Usage

`pyproject.toml` and `uv.lock` pin the environment of the committed CPU results (Python 3.12, torch 2.11.0, numpy 2.0.0); `uv sync` creates it in `.venv/`, and `uv run python ...` runs any command below in it. `requirements.txt` gives looser lower bounds.

```bash
pip install -r requirements.txt
python pinn.py                  # formulation B
python pinn.py --bc value       # formulation A (original)
```

Every execution writes into its own new directory `results/<run-id>/`, where the run id is the UTC time, the device and the git commit. The committed files `pinn_result.png` and `results/ab_results*` are the historical results: no command writes to them, and an existing run directory is not replaced unless `--overwrite` is given.

Reproduce the comparison and figures (about 25 min for five seeds at 15 000 epochs on a laptop CPU):

```bash
python run_ab.py --seeds 42 0 1 2 3
python run_ab.py --seeds 42 0 1 2 3 --epochs 30000
python plot_ab.py --run-dir results/<run-id>
```

Classical baselines (seconds) and the DeepXDE comparison (about 16 min for five seeds on a laptop CPU; DeepXDE is in the optional uv group `deepxde`):

```bash
uv run python run_classical.py
uv sync --group deepxde
DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds 42 0 1 2 3
```

`run_ab.py` trains every run of every execution (nothing is cached), and stores the per-run records, the checkpoints, the timings and the environment in the run directory. `plot_ab.py` writes its figures to `results/<run-id>/figures/`.

### Devices

All scripts take `--device cpu|mps|cuda|auto`. CPU is the default and is the device of every result in this README. An explicit `mps` or `cuda` that is not available is an error, and `auto` picks CUDA, then MPS, then CPU. On an accelerator the network is still initialised on CPU and the training points are still drawn from the CPU random generator before being moved, so the initialisation and the points are the same on every device; the trained networks then agree up to floating-point round-off accumulated over the optimisation, not bit for bit.

```bash
python smoke.py --device cuda   # short device check, 200 iterations, not a result
python run_ab.py --device cuda
```

Running on a remote NVIDIA GPU is described in [REMOTE_GPU.md](REMOTE_GPU.md), with launchers for Google Colab (`colab/run_cuda.ipynb`) and Kaggle (`kaggle/run_cuda.ipynb`) that run the same code. Tesla T4 CUDA validation and reproducibility results are documented in [REMOTE_GPU.md](REMOTE_GPU.md#measured-results-on-a-tesla-t4), with the supporting evidence in [cuda_results/](cuda_results/).

### Tests

`python -m pytest tests -q` (needs `pytest`; `nbformat` for the notebook checks, both in the uv `dev` group). The suite runs on CPU without network access. The tests check the boundary loss terms, the autograd connection of $u_x$, that the exact solution satisfies the PDE and both periodicity conditions, the relative-error formula, and that `derivative_bc=False` reproduces the original training loop exactly. They also check device selection, that the sampled points are identical on CPU and on an accelerator, that checkpoints load on CPU, and that the historical result files cannot be overwritten.
