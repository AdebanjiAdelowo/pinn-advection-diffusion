"""
DeepXDE (PyTorch backend) PINN for the same periodic advection-diffusion problem.

This is an independent implementation of formulation B (value and derivative
periodicity) in a widely used PINN library, matched to the base study wherever
DeepXDE allows it:

    network       2 -> 4 x 64 tanh -> 1
    loss          mean-squared PDE, IC, periodic value and periodic derivative terms, unit weights
    optimiser     Adam, lr 1e-3, StepLR(step 5000, gamma 0.5), 15 000 iterations
    points        2000 domain, 200 initial, about 100 periodic boundary pairs,
                  drawn uniformly at random and redrawn every iteration

Differences that remain, by construction of the library:

    initialisation  Glorot normal (DeepXDE's usual choice) instead of PyTorch's nn.Linear default
    random streams  DeepXDE draws points with numpy, the base study with torch, so a seed does
                    not give the same points or weights in the two implementations
    boundary pairs  exactly 100 per iteration, as in the base study, through a geometry subclass
                    (`_PeriodicSlab`) that puts half the boundary points at x = 0 and half at
                    x = 1, at uniformly random times; DeepXDE's own sampler splits them at random,
                    and its resampler refuses a changing count
    PDE points      DeepXDE also evaluates the PDE residual at the IC and BC points

The trained network is wrapped as a module `(x, t) -> u` and scored by
`diagnostics.all_metrics`, on exactly the grids used for the base study.

Run with DDE_BACKEND=pytorch.
"""

import os

import numpy as np
import torch
import torch.nn as nn

from pinn import C, NU, T

os.environ.setdefault("DDE_BACKEND", "pytorch")

NUM_DOMAIN, NUM_INITIAL, NUM_BOUNDARY = 2000, 200, 200  # 100 at x = 0 and 100 at x = 1


def import_deepxde():
    """Import DeepXDE on the PyTorch backend and keep every tensor on CPU.

    On import, DeepXDE makes CUDA or Apple MPS the default torch device when either is
    available. All results of this study are CPU results, so the default is reset.
    """
    import deepxde as dde

    if dde.backend.backend_name != "pytorch":
        raise RuntimeError("set DDE_BACKEND=pytorch before importing deepxde")
    torch.set_default_device("cpu")
    return dde


def _periodic_slab(T_final: float = T):
    dde = import_deepxde()

    class _PeriodicSlab(dde.geometry.GeometryXTime):
        """[0, 1] x [0, T] whose random boundary points are n/2 at x = 0 and n/2 at x = 1.

        Boundary and initial points are recognised by exact equality. DeepXDE's
        tolerance-based test (float32) otherwise counts an occasional interior point
        with t ~ 1e-7 as an initial point, which changes the number of IC points
        between redraws and stops training.
        """

        def on_boundary(self, x):
            return (x[:, 0] == 0) | (x[:, 0] == 1)

        def on_initial(self, x):
            return x[:, -1] == self.timedomain.t0

        def random_boundary_points(self, n, random="pseudo"):
            half = n // 2
            t = self.timedomain.random_points(half, random=random)
            left = np.hstack([np.zeros((half, 1)), t])
            right = np.hstack([np.ones((half, 1)), t])
            return np.vstack([left, right]).astype(dde.config.real(np))

    return _PeriodicSlab(dde.geometry.Interval(0, 1), dde.geometry.TimeDomain(0, T_final))


def build_model(seed: int = 42, c: float = C, nu: float = NU, derivative_bc: bool = True,
                train_distribution: str = "pseudo"):
    dde = import_deepxde()
    dde.config.set_random_seed(seed)
    domain = _periodic_slab()

    def pde(x, u):
        return (dde.grad.jacobian(u, x, i=0, j=1) + c * dde.grad.jacobian(u, x, i=0, j=0)
                - nu * dde.grad.hessian(u, x, i=0, j=0))

    def left_boundary(x, on_boundary):
        return on_boundary and x[0] == 0

    bcs = [dde.icbc.PeriodicBC(domain, 0, left_boundary, derivative_order=0)]
    if derivative_bc:
        bcs.append(dde.icbc.PeriodicBC(domain, 0, left_boundary, derivative_order=1))
    ic = dde.icbc.IC(domain, lambda x: np.sin(2 * np.pi * x[:, 0:1]), lambda _, on_initial: on_initial)
    # DeepXDE (PyTorch backend) caches IC targets by id() of the point array, assuming the
    # points never change. With resampling, a new array can reuse a freed id and receive the
    # targets of the previous points; training then collapses to u = 0. Recompute every time.
    ic.func = lambda X, beg, end, _aux=None: dde.backend.as_tensor(np.sin(2 * np.pi * X[beg:end, 0:1]))
    data = dde.data.TimePDE(domain, pde, [*bcs, ic], num_domain=NUM_DOMAIN,
                            num_boundary=NUM_BOUNDARY, num_initial=NUM_INITIAL,
                            train_distribution=train_distribution)
    net = dde.nn.FNN([2, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    return dde.Model(data, net)


def train(seed: int = 42, iterations: int = 15000, resample_every: int = 1, derivative_bc: bool = True,
          verbose: bool = False):
    """Train one DeepXDE network on CPU. Returns (model, loss_history)."""
    dde = import_deepxde()

    model = build_model(seed=seed, derivative_bc=derivative_bc)
    model.compile("adam", lr=1e-3, decay=("step", 5000, 0.5))
    callbacks = []
    if resample_every:
        callbacks.append(dde.callbacks.PDEPointResampler(period=resample_every, pde_points=True,
                                                         bc_points=True))
    loss_history, _ = model.train(iterations=iterations, callbacks=callbacks,
                                  display_every=max(1, iterations // 30),
                                  verbose=1 if verbose else 0)
    devices = {p.device.type for p in model.net.parameters()}
    if devices != {"cpu"}:
        raise RuntimeError(f"DeepXDE network is on {devices}, expected CPU")
    return model, loss_history


class DeepXDEAsModule(nn.Module):
    """Expose a DeepXDE network with the `(x, t) -> u` interface used by `diagnostics`."""

    def __init__(self, dde_model):
        super().__init__()
        self.net = dde_model.net

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t], dim=1))
