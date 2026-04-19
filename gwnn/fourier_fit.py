"""
gwnn.fourier_fit — Fourier-Spherical Ansatz for Wavefunction Fitting
====================================================================

Provides a parametric ansatz for hydrogen wavefunctions that bridges
analytical theory and neural-network approaches:

    ψ_ansatz(r, θ, φ) = R_fourier(r) · Y_l^m(θ, φ)

where the radial part uses a Fourier-damped basis:

    R_fourier(r) = Σ_{k=1}^{N} A_k · sin(ω_k · r + φ_k) · exp(−γ_k · r)

This is a physics-motivated generalisation of the exact hydrogen radial
functions R_{nl}(r): the Laguerre-polynomial × exponential structure is
approximated by a sum of damped sinusoids.

Why a parametric ansatz?
------------------------
* Interpretable: each basis term has a physical role
  (frequency ω_k ~ radial oscillation, decay γ_k ~ orbital extent)
* Compact: 4·N parameters vs a full neural network
* Exact angular structure: multiplying by Y_l^m enforces the correct
  angular nodal structure by construction
* Good initial guess for neural-network initialisation

The parameters (A, ω, φ, γ) are fit via nonlinear least squares
(scipy.optimize.curve_fit) to the complex wavefunction values on a
3D Cartesian grid.

References
----------
Elgharably, Y. (2025). Thesis Section on Fourier-Spherical Ansatz fitting,
Tables 8.2–8.6 (relative fit errors per quantum state).
"""

import numpy as np
import json
import os
from datetime import datetime

import pandas as pd
from scipy.special import sph_harm, factorial, eval_genlaguerre
from scipy.optimize import curve_fit
from tqdm import tqdm


# ── Analytical target ─────────────────────────────────────────────────────────

a0 = 1.0  # Bohr radius in atomic units

def radial_wavefunction(n: int, l: int, r: np.ndarray) -> np.ndarray:
    """Exact hydrogen radial wavefunction R_{nl}(r)."""
    rho  = 2 * r / (n * a0)
    norm = np.sqrt((2 / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    L    = eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    return norm * (rho**l) * np.exp(-rho / 2) * L


def psi_func(x, y, z, n, l, m, eps=1e-12):
    """Exact hydrogen wavefunction ψ_{nlm} in Cartesian coordinates."""
    r     = np.sqrt(x*x + y*y + z*z) + eps
    theta = np.arccos(z / r)
    phi   = np.arctan2(y, x)
    R     = radial_wavefunction(n, l, r)
    Y     = sph_harm(m, l, phi, theta)
    return R * Y   # complex


# ── Fourier-spherical ansatz ──────────────────────────────────────────────────

def radial_fourier(r: np.ndarray,
                   A: np.ndarray,
                   k: np.ndarray,
                   phi_shift: np.ndarray,
                   gamma: np.ndarray) -> np.ndarray:
    """
    Damped-sinusoid radial basis:
        R(r) = Σ_j A_j · sin(k_j · r + φ_j) · exp(−γ_j · r)

    Parameters
    ----------
    r         : (M,) radial distances
    A         : (N,) amplitudes
    k         : (N,) angular frequencies
    phi_shift : (N,) phase offsets
    gamma     : (N,) exponential decay rates (γ > 0)

    Returns
    -------
    R : (M,) radial function values
    """
    # Vectorised: r has shape (M,), parameters have shape (N,)
    # r[:, None] broadcasts to (M, N) → sum over N basis functions
    return np.sum(A * np.sin(k * r[:, None] + phi_shift) * np.exp(-gamma * r[:, None]), axis=1)


# Module-level state for l, m (used inside curve_fit callbacks)
_current_l = 0
_current_m = 0


def fourier_ansatz_complex(coords: np.ndarray, *params) -> np.ndarray:
    """
    Full complex ansatz ψ_ansatz = R_fourier(r) · Y_l^m(θ, φ).

    Parameters
    ----------
    coords : (M, 3) Cartesian grid points
    params : 4·N_basis float parameters [A_1..A_N, k_1..k_N, φ_1..φ_N, γ_1..γ_N]

    Returns
    -------
    psi : (M,) complex wavefunction values
    """
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    r        = np.sqrt(x*x + y*y + z*z)
    N_basis  = len(params) // 4
    A, k, phi_shift, gamma = np.split(np.array(params), 4)

    R   = radial_fourier(r, A, k, phi_shift, gamma)
    Y   = sph_harm(_current_m, _current_l,
                   np.arctan2(y, x), np.arccos(z / (r + 1e-12)))
    return R * Y


def model_for_fit(coords: np.ndarray, *params) -> np.ndarray:
    """
    Wrapper for curve_fit: returns [ψ_real, ψ_imag] concatenated.

    curve_fit fits real-valued functions, so we stack real and imaginary
    parts into one long vector of length 2M.
    """
    psi_c = fourier_ansatz_complex(coords, *params)
    return np.concatenate([psi_c.real, psi_c.imag])


# ── Fitting loop ──────────────────────────────────────────────────────────────

def fit_all_states(grid_size: int = 20,
                   Rmax: float = 15.0,
                   N_basis: int = 5,
                   n_max: int = 2,
                   outdir: str = None) -> tuple:
    """
    Fit the Fourier-spherical ansatz to all hydrogen states with n ≤ n_max.

    Loops over (n, l, m), builds a 3D Cartesian grid, evaluates the exact
    ψ_{nlm}, then fits the ansatz parameters by nonlinear least squares.

    Parameters
    ----------
    grid_size : number of grid points per spatial dimension
    Rmax      : grid extent in Bohr radii (should cover several orbital radii)
    N_basis   : number of damped-sinusoid basis functions
    n_max     : maximum principal quantum number to fit
    outdir    : output directory; auto-generated with timestamp if None

    Returns
    -------
    params_list : list of dicts with n, l, m, fit params, success flag
    results_df  : DataFrame with n, l, m, RelError columns
    """
    global _current_l, _current_m

    if outdir is None:
        outdir = f"fourier_fit_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(outdir, exist_ok=True)

    # Build Cartesian grid
    lin  = np.linspace(-Rmax, Rmax, grid_size)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing='ij')
    coords   = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)   # (M, 3)

    states      = [(n, l, m)
                   for n in range(1, n_max + 1)
                   for l in range(n)
                   for m in range(-l, l + 1)]
    params_list = []
    results     = []

    for n, l, m in tqdm(states, desc="Fitting ψ_{nlm}"):
        # Evaluate exact wavefunction on grid
        psi_c = psi_func(X.ravel(), Y.ravel(), Z.ravel(), n, l, m)
        ydata = np.concatenate([psi_c.real, psi_c.imag])   # (2M,)

        # Inject (l, m) into ansatz closure
        _current_l = l
        _current_m = m

        # Initial parameter guess and bounds
        p0 = np.concatenate([
            np.ones(N_basis) * 0.1,
            np.linspace(0.5, 5.0, N_basis),    # frequencies
            np.linspace(0, np.pi, N_basis),    # phases
            np.linspace(0.1, 1.0, N_basis),    # decay rates
        ])
        lb = np.concatenate([-10*np.ones(N_basis), 0.1*np.ones(N_basis),
                              np.zeros(N_basis),   0.01*np.ones(N_basis)])
        ub = np.concatenate([ 10*np.ones(N_basis),  10*np.ones(N_basis),
                               2*np.pi*np.ones(N_basis), 5*np.ones(N_basis)])

        try:
            popt, _ = curve_fit(model_for_fit, coords, ydata,
                                p0=p0, bounds=(lb, ub), maxfev=10000)
            fit_c   = fourier_ansatz_complex(coords, *popt)
            rel_err = np.linalg.norm(fit_c - psi_c) / np.linalg.norm(psi_c)
            success = True
        except Exception as e:
            popt    = None
            rel_err = np.nan
            success = False
            print(f"  Fit failed for (n={n}, l={l}, m={m}): {e}")

        params_list.append({
            "n": n, "l": l, "m": m,
            "params": None if popt is None else popt.tolist(),
            "success": success,
            "rel_error": float(rel_err) if success else None,
        })
        results.append([n, l, m, rel_err])

    # Save results
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(outdir, f"fit_params_{ts}.json"), "w") as f:
        json.dump(params_list, f, indent=2)

    results_df = pd.DataFrame(results, columns=["n", "l", "m", "RelError"])
    results_df.to_csv(os.path.join(outdir, f"fit_errors_{ts}.csv"), index=False)

    print(f"\n✓ Fitting complete. Results saved to: {outdir}")
    return params_list, results_df
