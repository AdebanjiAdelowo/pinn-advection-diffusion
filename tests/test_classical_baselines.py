import numpy as np
import pytest

import classical_baselines as cb


def test_fd_operator_is_exact_on_constants_and_periodic():
    L = cb.fd_operator(32)
    assert np.allclose(L @ np.ones(32), 0.0)
    # circulant: every row is a shift of the first
    for j in range(32):
        assert np.allclose(L[j], np.roll(L[0], j))


def test_second_order_convergence():
    rows = cb.convergence_study(ns=(32, 64, 128), repeats=1)
    orders = [r["observed_order"] for r in rows[1:]]
    assert all(1.9 < p < 2.1 for p in orders)
    assert rows[-1]["relative_l2_u"] < 1e-3


def test_pinn_grid_is_reproduced_point_for_point():
    x, t, U, _ = cb.on_pinn_grid()
    assert np.array_equal(x, np.linspace(0, 1, 300))
    assert np.allclose(t, np.linspace(0, cb.T, 150))
    assert np.array_equal(U[0], U[-1])  # x = 1 duplicates x = 0
    assert cb.relative_l2(U, cb.exact(x[:, None], t[None, :])) < 2e-4


@pytest.mark.parametrize("n", [16, 64])
def test_initial_condition_is_stored_exactly(n):
    x, t, U, _ = cb.crank_nicolson_fd(n, n_out=5)
    assert np.allclose(U[:, 0], np.sin(2 * np.pi * x))
