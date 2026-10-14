import numpy as np
import pytest
from fourier_reference import exact_solution, spectral_solution


@pytest.mark.parametrize("n_modes", [16, 32, 64])
def test_fourier_reference_matches_exact(n_modes):
    x = np.linspace(0, 1, 29, endpoint=False)[:, None]
    t = np.linspace(0, 0.5, 11)[None, :]
    err = np.max(np.abs(spectral_solution(x, t, n_modes=n_modes) - exact_solution(x, t)))
    assert err < 1e-12


def test_invalid_resolution():
    with pytest.raises(ValueError):
        spectral_solution(0.2, 0.1, n_modes=3)
