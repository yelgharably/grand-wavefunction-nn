"""
physics.numeric — Finite-Difference Differential Operators
===========================================================

Implements numerical approximations to differential operators needed for:
  * Computing the Laplacian ∇²ψ for the kinetic energy T̂ = −½∇²
  * Computing gradients ∂ψ/∂x for visualisation and physics loss

All operators use **central differences** which are second-order accurate:

  f'(x)  ≈ (f(x+h) − f(x−h)) / (2h)         + O(h²)
  f''(x) ≈ (f(x+h) − 2f(x) + f(x−h)) / h²   + O(h²)

The radial Laplacian in spherical coordinates (for 1D radial grids) includes
an extra 2/r term from the angular part of ∇²:

  ∇²f(r) = d²f/dr² + (2/r) df/dr

which is important for correctly computing energies of higher angular
momentum states.
"""

import numpy as np


def gradient_fd(f: np.ndarray, dx: float = 1e-3) -> np.ndarray:
    """
    First derivative using central finite differences.

    f'[i] ≈ (f[i+1] − f[i−1]) / (2·dx)

    Boundary points use one-sided differences to avoid index out-of-bounds.

    Parameters
    ----------
    f  : (N,) array — function values on a uniform grid
    dx : grid spacing

    Returns
    -------
    df : (N,) array — first derivative approximation
    """
    df        = np.empty_like(f)
    df[1:-1]  = (f[2:] - f[:-2]) / (2 * dx)   # central difference (interior)
    df[0]     = (f[1]  - f[0])  / dx            # forward difference (left edge)
    df[-1]    = (f[-1] - f[-2]) / dx            # backward difference (right edge)
    return df


def second_derivative_fd(f: np.ndarray, dx: float = 1e-3) -> np.ndarray:
    """
    Second derivative using central finite differences.

    f''[i] ≈ (f[i+1] − 2·f[i] + f[i−1]) / dx²

    Parameters
    ----------
    f  : (N,) array
    dx : grid spacing

    Returns
    -------
    d2f : (N,) array
    """
    d2f        = np.empty_like(f)
    d2f[1:-1]  = (f[2:] - 2*f[1:-1] + f[:-2]) / dx**2
    d2f[0]     = d2f[1]     # copy from first interior point
    d2f[-1]    = d2f[-2]
    return d2f


def laplacian_fd(psi: np.ndarray, r: np.ndarray = None, dr: float = 1e-3) -> np.ndarray:
    """
    Radial Laplacian ∇²ψ for a spherically symmetric function on a 1D grid.

    If r is provided, uses the full radial Laplacian in spherical coordinates:
        ∇²ψ = ψ'' + (2/r)·ψ'
    Otherwise falls back to the 1D second derivative ψ''.

    Parameters
    ----------
    psi : (N,) complex array — wavefunction values on radial grid
    r   : (N,) array — radial coordinates; if None, treats as 1D Cartesian
    dr  : grid spacing

    Returns
    -------
    lap_psi : (N,) complex array — Laplacian of ψ
    """
    d2psi = second_derivative_fd(psi, dx=dr)

    if r is None:
        return d2psi

    # Radial correction: (2/r) · ∂ψ/∂r
    dpsi   = gradient_fd(psi, dx=dr)
    eps    = 1e-10
    radial = (2.0 / (r + eps)) * dpsi

    return d2psi + radial
