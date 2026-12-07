# Classical baseline and DeepXDE comparison

Date: 7 December 2026. Code at commit `1bae0b1`, clean tree, CPU only (macOS arm64, Python 3.12.2, torch 2.11.0, numpy 2.0.0, DeepXDE 1.15.1). The machine was shared with other jobs, so wall times are indicative.

This compares the PINN with a standard numerical method and with a second PINN implementation. It is a study of the PINN method and its training, not a claim that PINNs are competitive solvers for this problem: for a linear, periodic, smooth problem like this one, classical methods are the right tool.

All errors are relative L2 errors of u over the same 300 × 150 space-time grid used for the base study, against the exact solution.

## 1. Results

| Method | Relative L2 error of u | Wall time (CPU) | Periodicity |
|---|---|---|---|
| Fourier spectral, 64 modes (`fourier_reference.py`) | 3.2e-16 | 0.035 s | exact by construction |
| Crank-Nicolson finite differences, 299 nodes, dt = 1.7e-3 (`classical_baselines.py`) | 1.13e-4 | 0.0033 s | exact by construction |
| PINN, base study, formulation A (value only), 5 seeds, 15 000 epochs | 5.64e-3 ± 0.46e-3 | about 150 s per run | soft penalty |
| PINN, base study, formulation B (value + derivative), 5 seeds, 15 000 epochs | 6.76e-3 ± 4.07e-3 | about 160 s per run | soft penalty |
| PINN, DeepXDE, formulation B, 5 seeds, 15 000 iterations | 1.77e-3 ± 0.43e-3 | 185 s ± 12 s per run | soft penalty |

Values are mean ± sample standard deviation over seeds 42, 0, 1, 2, 3. Base-study numbers are the committed `results/ab_results.json`, reproduced bit for bit on 7 December (see [PERIODIC_BC_EVIDENCE.md](PERIODIC_BC_EVIDENCE.md)).

Data: [evidence/classical_2026-12-07_results.csv](evidence/classical_2026-12-07_results.csv), [evidence/deepxde_2026-12-07_15000it_results.csv](evidence/deepxde_2026-12-07_15000it_results.csv).

## 2. Classical baseline

Crank-Nicolson uses second-order central differences in space on a uniform periodic grid and the Crank-Nicolson rule in time. Each step solves a dense linear system (numpy LU), with no Fourier transform, so it is independent of the spectral reference. With 299 periodic nodes plus the duplicate node x = 1, its grid is exactly the 300-point PINN evaluation grid, so no interpolation is involved.

Grid refinement with h and dt refined together (dt = h), errors on each grid's own nodes:

| n | dt | Relative L2 | Observed order | Wall time |
|---|---|---|---|---|
| 16 | 6.25e-2 | 4.96e-2 | | 4.5e-5 s |
| 32 | 3.13e-2 | 1.28e-2 | 1.96 | 6.8e-5 s |
| 64 | 1.56e-2 | 3.23e-3 | 1.98 | 1.2e-4 s |
| 128 | 7.81e-3 | 8.10e-4 | 1.99 | 3.5e-4 s |
| 256 | 3.91e-3 | 2.03e-4 | 2.00 | 1.5e-3 s |
| 512 | 1.95e-3 | 5.08e-5 | 2.00 | 8.3e-3 s |

The observed order is 2, as expected. Crank-Nicolson on 64 nodes (3.2e-3) is already as accurate as the PINN mean; on the PINN grid it is about 60 times more accurate than the base-study PINN, in milliseconds rather than minutes. The spectral solution is exact to round-off because the initial condition is a single Fourier mode, which makes it a reference rather than a fair competitor.

What the classical comparison does not cover: the problem is linear, smooth and periodic, which favours classical methods. Cases where a PINN is often argued to help (inverse problems, sparse data, irregular geometry, high dimension) are not tested here.

## 3. DeepXDE comparison

### Setup, matched to the base study where DeepXDE allows

Formulation B, unit loss weights, network 2 → 4 × 64 tanh → 1, Adam with learning rate 1e-3 halved every 5000 iterations, 15 000 iterations, and per iteration 2000 PDE points, 200 initial points and exactly 100 periodic boundary pairs, all redrawn every iteration. Every network is scored by the same `diagnostics.all_metrics` code as the base study.

Remaining differences, which the comparison cannot separate:

1. Initialisation: Glorot normal (DeepXDE) against PyTorch's `nn.Linear` default (base study).
2. DeepXDE also evaluates the PDE residual at the 200 initial and 200 boundary points.
3. Random streams: DeepXDE draws points with numpy, the base study with torch. A seed therefore gives different weights and points in the two implementations, so the seeds are not paired across implementations and only distributions are compared.

### Results

| Metric (mean ± SD, 5 seeds) | Base study A | Base study B | DeepXDE B |
|---|---|---|---|
| Relative L2 of u | 5.64e-3 ± 0.46e-3 | 6.76e-3 ± 4.07e-3 | 1.77e-3 ± 0.43e-3 |
| Relative L2 of u_x | 8.40e-3 ± 2.58e-3 | 6.62e-3 ± 1.28e-3 | 3.61e-3 ± 1.08e-3 |
| PDE residual, RMS | 3.90e-3 ± 0.91e-3 | 1.05e-2 ± 0.20e-2 | 4.85e-3 ± 0.17e-3 |
| Initial-condition error, RMS | 3.25e-3 ± 0.46e-3 | 5.88e-3 ± 1.80e-3 | 2.37e-3 ± 0.69e-3 |
| RMS of u(0,t) - u(1,t) | 4.08e-3 ± 1.09e-3 | 3.68e-3 ± 1.06e-3 | 2.25e-3 ± 0.43e-3 |
| RMS of u_x(0,t) - u_x(1,t) | 1.31e-1 ± 3.8e-2 | 9.18e-3 ± 5.61e-3 | 4.49e-3 ± 1.64e-3 |

Every DeepXDE seed (1.38e-3 to 2.42e-3) has a lower relative L2 error than every base-study run of either formulation at 15 000 epochs (A: 5.14e-3 to 6.16e-3; B: 2.33e-3 to 1.28e-2). The DeepXDE spread across seeds is also much smaller than base-study B's.

### Interpretation

With the same loss terms, network size and budget, the DeepXDE implementation of formulation B trains to a lower error and a lower PDE residual than the base implementation, and avoids the PDE-residual increase seen for base-study B. This independent implementation supports the base study's conclusion that B's weak result at 15 000 epochs is an optimisation issue rather than a flaw in the corrected formulation. Which of the three remaining differences causes it, most plausibly the initialisation, was not tested. A follow-up would vary one factor at a time.

It does not show that DeepXDE is generally better, and the DeepXDE PINN remains about 15 times less accurate than Crank-Nicolson on the same grid, at about 50 000 times the cost.

## 4. DeepXDE issues found and how they were handled

Both are covered by tests in `tests/test_deepxde_comparison.py`.

1. **Stale initial-condition targets under resampling.** On the PyTorch backend, DeepXDE caches IC target values by the Python `id()` of the point array, assuming the points never change. When points are redrawn, a new array can reuse a freed id and receive the targets of the previous points. Training then collapsed to u ≈ 0: after 1000 iterations the IC loss stayed at 0.49 and the relative L2 error at 1.0, for three initialisations and two seeds, while fixed points trained normally. `deepxde_comparison.py` replaces the cached IC function with one that is recomputed each time; after the fix, resampled training at 1000 iterations matched the fixed-point runs.
2. **Silent accelerator selection.** Importing DeepXDE sets the torch default device to MPS (or CUDA) when available, so the first timing check ran on the Apple GPU. `import_deepxde()` resets the default to CPU, and `train` refuses to return a network that is not on CPU.

Two smaller adaptations: a geometry subclass places exactly 100 boundary points at each end at the same random times (DeepXDE's sampler splits them at random and its resampler stops if the count changes), and boundary and initial points are recognised by exact equality, because DeepXDE's float32 tolerance occasionally counted an interior point with t ≈ 3.5e-7 as an initial point.

## 5. Reproducing

```bash
uv sync --group deepxde
uv run python run_classical.py
DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds 42 0 1 2 3
```

The classical run takes seconds. The DeepXDE run took about 16 minutes on this machine (5 × 185 s).

## 6. Limitations

- One linear PDE with one smooth initial condition; five seeds per implementation; one training budget for DeepXDE.
- DeepXDE and the base study differ in initialisation, PDE-point set and random streams, so the DeepXDE advantage cannot be attributed to one cause.
- DeepXDE was not run for formulation A or at 30 000 iterations.
- Wall times come from a shared machine. The classical and PINN costs differ by four to five orders of magnitude, so the conclusion does not depend on that noise.
- DeepXDE's own determinism holds on this machine (a test checks bit-identical weights for a fixed seed); it was not checked across platforms.
