"""Independent periodic Fourier reference for 1D advection-diffusion."""
import numpy as np


def spectral_solution(x, t, c=1.0, nu=0.05, n_modes=64):
    """FFT-evolve sinusoidal initial data on an n_modes periodic grid.

    Returns values at arbitrary x in [0,1) using Fourier synthesis.
    """
    if n_modes < 4 or n_modes % 2:
        raise ValueError("n_modes must be even and >= 4")
    grid = np.arange(n_modes) / n_modes
    u0 = np.sin(2 * np.pi * grid)
    coefficients = np.fft.fft(u0) / n_modes
    modes = np.fft.fftfreq(n_modes, d=1 / n_modes)
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    result = np.zeros(x.shape, dtype=np.complex128)
    for mode, coefficient in zip(modes, coefficients):
        k = 2 * np.pi * mode
        result += coefficient * np.exp((-1j * c * k - nu * k*k) * t + 1j * k * x)
    return result.real


def exact_solution(x, t, c=1.0, nu=0.05):
    return np.exp(-nu * (2*np.pi)**2 * np.asarray(t)) * np.sin(2*np.pi*(np.asarray(x)-c*np.asarray(t)))
