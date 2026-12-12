# Classical baseline and DeepXDE comparison

Date: 7 December 2026. Code at commit `1bae0b1`, clean tree, CPU only (macOS arm64, Python 3.12.2, torch 2.11.0, numpy 2.0.0, DeepXDE 1.15.1). The machine was shared with other jobs, so wall times are indicative.

This compares the PINN with a standard numerical method and with a second PINN implementation. It is a study of the PINN method and its training, not a claim that PINNs are competitive solvers for this problem: for a linear, periodic, smooth problem like this one, classical methods are the right tool.

All errors are relative L2 errors of u over the same 300 × 150 space-time grid used for the base study, against the exact solution.

**Update, 12 December 2026:** sections 1, 3 and 4 report the first five seeds. Section 5 adds fifteen seeds per configuration and supersedes their reading of the DeepXDE gap: with matched initialisation and residual points, no difference between the implementations is detected.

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

Every DeepXDE seed (1.38e-3 to 2.42e-3) has a lower relative L2 error than every run of formulation A (5.14e-3 to 6.16e-3) and than four of the five runs of B (2.33e-3 to 1.28e-2). The ranges of DeepXDE and B overlap slightly: the best B run (seed 42, 2.33e-3) is below the worst DeepXDE run (seed 3, 2.42e-3). The DeepXDE spread across seeds is also much smaller than base-study B's.

### Interpretation

With the same loss terms, network size and budget, the DeepXDE implementation of formulation B trains to a lower error and a lower PDE residual than the base implementation, and avoids the PDE-residual increase seen for base-study B. This independent implementation supports the base study's conclusion that B's weak result at 15 000 epochs is an optimisation issue rather than a flaw in the corrected formulation. Section 4 tests the remaining differences one at a time: the initialisation accounts for most of the gap. Section 5 shows that the rest was sampling variation.

It does not show that DeepXDE is generally better, and the DeepXDE PINN remains about 15 times less accurate than Crank-Nicolson on the same grid (about 30 times over the 20 seeds of section 5), at about 50 000 times the cost.

## 4. One-factor-at-a-time test of the gap

Run on 7 December 2026 at `4ba2d57` (clean tree, CPU, shared machine), 15 000 epochs, seeds 42, 0, 1, 2, 3.

**Design.** Two switches were added to `pinn.train`, each reproducing one DeepXDE difference in this repository's implementation of formulation B:

- `init="glorot_normal"`: Xavier-normal weights and zero biases, DeepXDE's "Glorot normal";
- `pde_on_ic_bc=True`: the PDE residual is also evaluated at the 200 initial points and at both ends of the 100 periodic pairs (2400 points), as in DeepXDE.

Neither switch draws from the main random stream (the Glorot weights come from a separate generator seeded with the same seed), so for each seed every training batch is identical to the committed formulation-B run. Each configuration is therefore paired seed by seed with `results/ab_results.json`, which reproduces bit for bit. Tests check that the switches leave the random stream unchanged and that the default path is bit-identical to the code at `3a943c7`. The third difference, the random streams, is not a mechanism and cannot be switched; it is what is left over. Data: [evidence/ablation_2026-12-07_15000epochs_results.csv](evidence/ablation_2026-12-07_15000epochs_results.csv).

```bash
uv run python run_ablation.py --seeds 42 0 1 2 3
```

**Relative L2 error of u, per seed (42, 0, 1, 2, 3):**

| Configuration | 42 | 0 | 1 | 2 | 3 | Mean ± SD | Geometric mean |
|---|---|---|---|---|---|---|---|
| B, committed | 2.33e-3 | 4.02e-3 | 1.28e-2 | 6.42e-3 | 8.20e-3 | 6.76e-3 ± 4.07e-3 | 5.76e-3 |
| B + Glorot initialisation | 3.36e-3 | 5.70e-3 | 1.81e-3 | 2.03e-3 | 2.29e-3 | 3.04e-3 ± 1.60e-3 | 2.76e-3 |
| B + PDE at IC/BC points | 2.57e-3 | 2.40e-3 | 1.61e-2 | 3.45e-3 | 6.35e-3 | 6.18e-3 ± 5.78e-3 | 4.65e-3 |
| B + both | 2.71e-3 | 3.02e-3 | 8.92e-3 | 1.55e-3 | 2.60e-3 | 3.76e-3 ± 2.94e-3 | 3.12e-3 |
| DeepXDE B (not paired) | 1.63e-3 | 1.98e-3 | 1.43e-3 | 1.38e-3 | 2.42e-3 | 1.77e-3 ± 0.43e-3 | 1.73e-3 |

**Paired counts against committed B (lower in how many of 5 seeds):**

| Configuration | Rel. L2 of u | PDE residual RMS | IC error RMS | Rel. L2 of u_x | Share of the log gap to DeepXDE closed |
|---|---|---|---|---|---|
| + Glorot | 3/5 | 5/5 (1.05e-2 → 6.7e-3) | 5/5 (5.9e-3 → 2.9e-3) | 5/5 | 61 % |
| + PDE at IC/BC | 3/5 | 5/5 (→ 8.1e-3) | 4/5 | 3/5 | 18 % |
| + both | 4/5 | 5/5 (→ 5.8e-3) | 5/5 (→ 3.4e-3) | 5/5 | 51 % |

"Share of the log gap" is log(geometric-mean error of B / of the configuration) divided by log(geometric-mean error of B / of DeepXDE), where the gap is a factor of 3.3.

**Findings.**

1. The initialisation is the main factor. With Glorot initialisation alone, the PDE residual, the initial-condition error and the relative error of u_x all fall in every seed (the periodic derivative mismatch falls in 4 of 5); the mean error of u halves and its spread across seeds falls from 4.07e-3 to 1.60e-3. B's raised PDE residual at 15 000 epochs is partly an initialisation effect: 6.7e-3 with Glorot, against 1.05e-2 for B and 3.9e-3 for A with the default initialisation, so Glorot removes about 58 % of B's excess over A.
2. The error of u itself does not improve in every seed: it rises for seeds 42 and 0. So the initialisation improves the typical and worst-case runs rather than every run.
3. Evaluating the PDE at the IC and boundary points has a small, inconsistent effect on its own (geometric mean 0.81 of B, worse for seed 1) and adds nothing on top of Glorot (both: 3.12e-3 against 2.76e-3 for Glorot alone).
4. The two factors together do not reproduce DeepXDE: only seed 2 of "both" falls in DeepXDE's range (1.38e-3 to 2.42e-3), and seed 1 stays at 8.9e-3. About half of the gap on a log scale is explained; the rest is attributable to the random streams (different points and weights, seen through only five seeds per implementation) or to an implementation difference not identified here. This test cannot separate those two; section 5 does.

The bottom line is unchanged: the corrected formulation B is sensitive to how it is initialised and optimised, and the initialisation is a clear, measured part of that.

## 5. Fifteen more seeds: the leftover gap was sampling variation

Run on 12 December 2026 at `558c27b` (clean tree, CPU, shared machine), 60 runs of 15 000 iterations. The seeds, the analysis and how the result would be read were committed before the runs: [EXTRA_SEEDS_PROTOCOL.md](EXTRA_SEEDS_PROTOCOL.md). No run was dropped or repeated.

| Relative L2 of u | B | B + Glorot | B + both | DeepXDE B |
|---|---|---|---|---|
| New seeds 4 to 18, mean ± SD | 7.98e-3 ± 5.11e-3 | 3.52e-3 ± 3.16e-3 | 2.98e-3 ± 1.94e-3 | 4.03e-3 ± 2.71e-3 |
| New seeds, geometric mean | 6.72e-3 | 2.69e-3 | 2.54e-3 | 3.49e-3 |
| All 20 seeds, mean ± SD | 7.68e-3 ± 4.80e-3 | 3.40e-3 ± 2.82e-3 | 3.18e-3 ± 2.17e-3 | 3.47e-3 ± 2.54e-3 |
| All 20 seeds, geometric mean | 6.47e-3 | 2.70e-3 | 2.67e-3 | 2.93e-3 |

Ratios of geometric means with 95 % intervals (unpaired Welch against DeepXDE, paired against B):

| Comparison | New seeds | All 20 seeds |
|---|---|---|
| **B + both / DeepXDE (primary: new seeds)** | **0.73 [0.48, 1.09]** | 0.91 [0.63, 1.31] |
| B + Glorot / DeepXDE | 0.77 [0.48, 1.23] | 0.92 [0.63, 1.36] |
| B / DeepXDE | 1.93 [1.27, 2.92] | 2.21 [1.53, 3.19] |
| B + Glorot / B | 0.40 [0.23, 0.70], lower in 12/15 | 0.42 [0.26, 0.67], lower in 15/20 |
| B + both / B | 0.38 [0.24, 0.60], lower in 14/15 | 0.41 [0.29, 0.60], lower in 18/20 |

Mann-Whitney p values for the three comparisons with DeepXDE on the new seeds, in the same order: 0.068, 0.12, 0.0048.

**Findings.**

1. The primary interval includes 1, so no remaining difference between B + both and DeepXDE is detected. The factor of 1.8 in DeepXDE's favour seen with five seeds lies outside the new interval, and the new point estimate is in the other direction. This does not prove the implementations equivalent: differences of up to about a factor of two in this repository's favour remain compatible with the new seeds.
2. The first five DeepXDE runs were unusually good. The new ones have twice the geometric mean error (3.49e-3 against 1.73e-3) and a range of 1.36e-3 to 1.28e-2, so DeepXDE's small spread in section 3 was also a small-sample effect.
3. The initialisation effect holds: Glorot alone lowers the error of u by a factor of about 2.4, and evaluating the PDE at the initial and boundary points adds no clear gain in the error of u.
4. B with the default initialisation remains worse than DeepXDE, by a factor of about two rather than the 3.3 seen with five seeds.

| Seed | B | B + Glorot | B + both | DeepXDE B (not paired) |
|---|---|---|---|---|
| 4 | 2.74e-03 | 1.21e-02 | 1.93e-03 | 4.85e-03 |
| 5 | 4.43e-03 | 3.25e-03 | 1.72e-03 | 2.15e-03 |
| 6 | 9.75e-03 | 9.00e-03 | 7.78e-03 | 5.07e-03 |
| 7 | 4.90e-03 | 4.98e-03 | 2.11e-03 | 2.60e-03 |
| 8 | 1.57e-02 | 3.83e-03 | 4.70e-03 | 1.28e-02 |
| 9 | 5.95e-03 | 1.51e-03 | 3.68e-03 | 4.14e-03 |
| 10 | 5.22e-03 | 1.73e-03 | 3.98e-03 | 2.17e-03 |
| 11 | 1.71e-02 | 1.60e-03 | 1.45e-03 | 5.19e-03 |
| 12 | 1.03e-02 | 1.52e-03 | 1.42e-03 | 2.87e-03 |
| 13 | 8.40e-03 | 1.84e-03 | 2.09e-03 | 1.36e-03 |
| 14 | 4.21e-03 | 4.85e-03 | 2.45e-03 | 4.56e-03 |
| 15 | 4.68e-03 | 1.80e-03 | 2.42e-03 | 4.10e-03 |
| 16 | 4.29e-03 | 1.57e-03 | 6.19e-03 | 2.53e-03 |
| 17 | 1.80e-02 | 2.07e-03 | 1.46e-03 | 2.95e-03 |
| 18 | 4.08e-03 | 1.21e-03 | 1.34e-03 | 3.11e-03 |

Data: [base B](evidence/base_B_2026-12-12_15000_seeds4-18_results.csv), [ablation](evidence/ablation_2026-12-12_15000_seeds4-18_results.csv), [DeepXDE](evidence/deepxde_2026-12-12_15000_seeds4-18_results.csv).

## 6. DeepXDE issues found and how they were handled

Both are covered by tests in `tests/test_deepxde_comparison.py`.

1. **Stale initial-condition targets under resampling.** On the PyTorch backend, DeepXDE caches IC target values by the Python `id()` of the point array, assuming the points never change. When points are redrawn, a new array can reuse a freed id and receive the targets of the previous points. Training then collapsed to u ≈ 0: after 1000 iterations the IC loss stayed at 0.47 to 0.50 for three initialisations and two seeds, while fixed points trained normally. The relative L2 error, measured for seed 0 after 300 and after 2000 iterations, was about 1.0. `deepxde_comparison.py` replaces the cached IC function with one that is recomputed each time; after the fix, resampled training at 1000 iterations matched the fixed-point runs.
2. **Silent accelerator selection.** Importing DeepXDE sets the torch default device to MPS (or CUDA) when available, so the first timing check ran on the Apple GPU. `import_deepxde()` resets the default to CPU, and `train` refuses to return a network that is not on CPU.

Two smaller adaptations: a geometry subclass places exactly 100 boundary points at each end at the same random times (DeepXDE's sampler splits them at random and its resampler stops if the count changes), and boundary and initial points are recognised by exact equality, because DeepXDE's float32 tolerance occasionally counted an interior point with t ≈ 3.5e-7 as an initial point.

## 7. Reproducing

```bash
uv sync --group deepxde
uv run python run_classical.py
DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds 42 0 1 2 3

# section 5, about 3 hours
SEEDS="4 5 6 7 8 9 10 11 12 13 14 15 16 17 18"
uv run python run_ab.py --formulations B --seeds $(echo $SEEDS)
uv run python run_ablation.py --configs B_glorot B_both --seeds $(echo $SEEDS)
DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds $(echo $SEEDS)
uv run --group deepxde python analyze_seeds.py results/ab_results.csv docs/evidence/{ablation,deepxde,base_B}_*.csv
```

The classical run takes seconds. The DeepXDE run took about 16 minutes on this machine (5 × 185 s).

## 8. Limitations

- One linear PDE with one smooth initial condition; 20 seeds per implementation (5 for B + PDE at IC/BC points alone and for A); one training budget for DeepXDE.
- Only one Glorot variant (normal, zero biases) was tested. The error varies by up to a factor of ten between seeds, so five-seed comparisons of these configurations are unreliable.
- DeepXDE was not run for formulation A or at 30 000 iterations.
- Wall times come from a shared machine. The classical and PINN costs differ by four to five orders of magnitude, so the conclusion does not depend on that noise.
- DeepXDE's own determinism holds on this machine (a test checks bit-identical weights for a fixed seed); it was not checked across platforms.
