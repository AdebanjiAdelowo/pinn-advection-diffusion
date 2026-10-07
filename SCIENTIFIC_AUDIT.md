# Scientific Audit — PINN for 1D Advection–Diffusion

## Verdict
The PDE is well posed and has a known exact periodic solution. A PINN is a legitimate demonstration method, although it is far more expensive and less accurate than classical spectral/finite-difference solvers for this simple linear problem.

The historical formulation enforced only (u(0,t)=u(1,t)). For the intended smooth periodic second-order spatial problem, the periodic trace must also match in derivative/flux. The repository's current default adds (u_x(0,t)=u_x(1,t)).

**Classification:** right problem; historical boundary formulation incomplete; current formulation corrected.

## Problem
[
u_t+c u_x=\nu u_{xx},quad x\in[0,1],
]
with sinusoidal initial data and periodic boundary conditions. The exact travelling/diffusing Fourier mode used in the tests satisfies the PDE, initial condition, value periodicity and derivative periodicity.

## PINN residual
Automatic differentiation correctly forms (u_t,u_x,u_{xx}). Tests independently evaluate the exact solution in the residual and verify both periodic traces.

## Historical formulation A
Value periodicity alone does not fully encode the intended periodic second-order spatial operator. A network can have equal endpoint values but unequal endpoint derivatives; the repository includes exactly such a counterexample test.

Formulation A should therefore remain only as a historical controlled experiment, not as the mathematically preferred problem statement.

## Corrected formulation B
The current default loss contains IC, PDE residual, value-periodicity and derivative-periodicity terms. This states the intended periodic problem correctly.

At the fixed training budget B does not reliably improve global L2 error and can increase measured PDE residual. That is an optimisation/loss-balancing result, not evidence that the derivative BC is unnecessary.

## Method appropriateness
PINNs are appropriate here for learning/benchmarking physics-informed optimisation and automatic differentiation. They are not computationally justified as the best numerical solver for a one-dimensional constant-coefficient linear PDE with an exact Fourier solution.

## Final classification
- Wrong PDE: **no**.
- Historical BC formulation: **incomplete**.
- Current BC formulation: **supported**.
- PINN method: **valid research/learning demonstration, not the efficient solver of choice for this PDE**.
- Negative A/B accuracy result: **retain; it demonstrates optimisation trade-offs rather than mathematical correctness of A**.
