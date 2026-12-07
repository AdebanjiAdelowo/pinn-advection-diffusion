"""
Classical numerical baselines for the periodic 1D advection-diffusion problem

    u_t + c u_x = nu u_xx,  x in [0, 1) periodic,  t in [0, T],  u(x, 0) = sin(2 pi x).

`crank_nicolson_fd` is a standard method-of-lines finite-difference solver:
second-order central differences in space on a uniform periodic grid and the
Crank-Nicolson rule in time, both second order. The linear system of each step
is solved with a dense LU factorisation (numpy), computed once; no Fourier
transform is used, so it is independent of `fourier_reference`.

Periodicity is built into the grid (node N is node 0), so value and derivative
periodicity hold exactly; that is the structural difference from a PINN, where
both are soft penalties.
"""

import time

import numpy as np

C, NU, T = 1.0, 0.05, 0.5


def exact(x, t, c=C, nu=NU):
    x, t = np.asarray(x, float), np.asarray(t, float)
    return np.exp(-nu * (2 * np.pi) ** 2 * t) * np.sin(2 * np.pi * (x - c * t))


def fd_operator(n: int, c: float = C, nu: float = NU) -> np.ndarray:
    """Dense periodic matrix L with (L u)_j = -c (u_{j+1}-u_{j-1})/(2h) + nu (u_{j+1}-2u_j+u_{j-1})/h^2."""
    h = 1.0 / n
    eye = np.eye(n)
    up, down = np.roll(eye, 1, axis=1), np.roll(eye, -1, axis=1)  # (up @ u)_j = u_{j+1}
    return -c * (up - down) / (2 * h) + nu * (up - 2 * eye + down) / h ** 2


def crank_nicolson_fd(n: int, n_out: int = 150, t_final: float = T, dt_max: float | None = None,
                      c: float = C, nu: float = NU):
    """Solve on the periodic grid x_j = j/n, j = 0..n-1.

    The solution is stored at `n_out` equally spaced output times in [0, t_final]
    (inclusive). Each output interval is split into equal sub-steps of size at
    most `dt_max` (default: the grid spacing h, a Courant number c dt/h <= 1).
    Returns (x, t_out, U) with U of shape (n, n_out), and the time step used.
    """
    h = 1.0 / n
    dt_max = h if dt_max is None else dt_max
    t_out = np.linspace(0.0, t_final, n_out)
    interval = t_out[1] - t_out[0]
    substeps = int(np.ceil(interval / dt_max - 1e-12))
    dt = interval / substeps
    L = fd_operator(n, c, nu)
    eye = np.eye(n)
    step = np.linalg.solve(eye - 0.5 * dt * L, eye + 0.5 * dt * L)  # one CN step as a matrix
    x = np.arange(n) * h
    U = np.empty((n, n_out))
    u = np.sin(2 * np.pi * x)
    U[:, 0] = u
    for k in range(1, n_out):
        for _ in range(substeps):
            u = step @ u
        U[:, k] = u
    return x, t_out, U, dt


def relative_l2(pred, ref) -> float:
    pred, ref = np.asarray(pred), np.asarray(ref)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def on_pinn_grid(n_out: int = 150, nx: int = 300):
    """Crank-Nicolson solution on exactly the 300 x 150 grid used to score the PINN.

    linspace(0, 1, 300) has spacing 1/299, so a periodic grid of n = 299 nodes plus
    the duplicate node x = 1 (= x = 0) reproduces it point for point.
    """
    x, t, U, dt = crank_nicolson_fd(nx - 1, n_out=n_out)
    x_full = np.append(x, 1.0)
    U_full = np.vstack([U, U[:1]])
    return x_full, t, U_full, dt


def convergence_study(ns=(16, 32, 64, 128, 256, 512), repeats: int = 3) -> list[dict]:
    """Error against the exact solution on each grid's own space-time nodes, and wall time.

    h and dt are refined together: the solution is stored every h in time
    (n T + 1 output times) with one Crank-Nicolson step per output, so dt = h.
    """
    rows = []
    for n in ns:
        times = []
        n_out = int(round(n * T)) + 1
        for _ in range(repeats):
            t0 = time.perf_counter()
            x, t, U, dt = crank_nicolson_fd(n, n_out=n_out)
            times.append(time.perf_counter() - t0)
        ref = exact(x[:, None], t[None, :])
        rows.append(dict(n=n, h=1.0 / n, dt=float(dt), n_out=n_out, relative_l2_u=relative_l2(U, ref),
                         max_abs_error_u=float(np.max(np.abs(U - ref))),
                         wall_s_median=float(np.median(times))))
    for prev, cur in zip(rows, rows[1:]):
        cur["observed_order"] = float(np.log(prev["relative_l2_u"] / cur["relative_l2_u"])
                                      / np.log(cur["n"] / prev["n"]))
    return rows
