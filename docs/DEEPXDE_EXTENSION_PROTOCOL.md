# DeepXDE forward-PINN validation extension

Status: IMPLEMENTED AND RUN (7 December 2026), formulation B, five seeds, 15 000 iterations, CPU. Results, deviations from this protocol and two DeepXDE issues found on the way: [CLASSICAL_AND_DEEPXDE_COMPARISON.md](CLASSICAL_AND_DEEPXDE_COMPARISON.md). The existing five-seed PyTorch A/B results remain the baseline.

## Controlled comparison
Implement the same PDE u_t+c u_x=nu u_xx with c=1, nu=0.05, T=0.5, sinusoidal initial condition and both value and derivative periodicity. Compare DeepXDE PyTorch backend with the existing implementation using matched evaluation grids, fixed seeds and transparent training budgets.

## Independent numerical baseline
Use a periodic Fourier spectral reference: for each mode k, evolve the initial Fourier coefficient by exp[(-i c k - nu k^2)t]. Compare with the analytic traveling decaying sine solution; report reference discretization convergence before comparing PINNs.

## Metrics
Relative space-time L2, PDE residual, IC RMS, periodic value mismatch, periodic derivative mismatch, wall time, hardware and across-seed variability. Preserve historical A/B and 30k-epoch diagnostic results; do not silently reclassify post-hoc tuning as a primary experiment.

Upstream: https://deepxde.readthedocs.io/en/latest/demos/pinn_forward.html
