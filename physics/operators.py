"""
physics.operators — Quantum Mechanical Operators
=================================================

Implements the kinetic and potential energy operators for a hydrogen-like atom
in the non-relativistic Born-Oppenheimer approximation.

In atomic units (ℏ = m_e = e = 1):

  Kinetic:   T̂ = −½ ∇²
  Potential: V̂ = −Z/r         (Z = 1 for hydrogen)
  Hamiltonian: Ĥ = T̂ + V̂

Energy eigenvalues for hydrogen:
  E_n = −Z²/(2n²)  →  E₁ = −0.5 Ha,  E₂ = −0.125 Ha, ...

These operators are used both to:
  1. Compute the Schrödinger residual loss (physics-informed training)
  2. Evaluate ⟨E⟩ = ⟨ψ|Ĥ|ψ⟩ as a model quality metric

Numerical implementation uses finite differences (see physics/numeric.py).
"""

import numpy as np
from .numeric import laplacian_fd


def kinetic_energy(psi: np.ndarray, dr: float = 1e-3) -> np.ndarray:
    """
    Kinetic energy density  T[ψ](r) = −½ ∇²ψ(r).

    In atomic units (ℏ = m_e = 1), the kinetic energy operator is T̂ = −½ ∇².
    For a free particle this gives p²/(2m); for a bound state it balances V̂.

    Parameters
    ----------
    psi : (N,) complex array — wavefunction values on a radial grid
    dr  : grid spacing (Bohr radii)

    Returns
    -------
    T_psi : (N,) — kinetic energy density (complex)
    """
    return -0.5 * laplacian_fd(psi, dr=dr)


def potential_energy(r: np.ndarray, Z: float = 1.0) -> np.ndarray:
    """
    Coulomb potential V(r) = −Z/r for a hydrogen-like atom.

    The singularity at r = 0 is handled by a small epsilon floor.

    Parameters
    ----------
    r : (N,) array of radial distances (Bohr radii); must be > 0
    Z : nuclear charge (default 1 for hydrogen)

    Returns
    -------
    V : (N,) real array — potential energy in Hartree
    """
    eps = 1e-10
    return -Z / (r + eps)


def hamiltonian_expectation(psi: np.ndarray,
                             r: np.ndarray,
                             dr: float = 1e-3,
                             Z: float = 1.0) -> float:
    """
    Expectation value of the Hamiltonian ⟨ψ|Ĥ|ψ⟩ on a 1D radial grid.

    ⟨E⟩ = ∫ ψ*(r) Ĥ ψ(r) r² dr  ≈  Σ_i ψ*_i (Ĥψ)_i r_i² Δr

    This is the variational energy estimate — useful for checking how close
    the trained model's output is to a true energy eigenstate.

    Parameters
    ----------
    psi : (N,) complex wavefunction values on radial grid
    r   : (N,) radial grid points (Bohr radii)
    dr  : grid spacing
    Z   : nuclear charge

    Returns
    -------
    E : float — energy expectation value (Hartree)
    """
    T_psi = kinetic_energy(psi, dr=dr)
    V     = potential_energy(r, Z=Z)
    H_psi = T_psi + V * psi                      # Ĥψ = T̂ψ + V̂ψ

    # ⟨ψ|Ĥ|ψ⟩ = ∫ ψ* (Ĥψ) r² dr  (radial integration weight r²)
    integrand = np.conj(psi) * H_psi * r**2
    E         = np.trapz(integrand, r).real      # imaginary part should be ≈0

    # Normalise: divide by ⟨ψ|ψ⟩ in case ψ is not perfectly normalised
    norm = np.trapz(np.abs(psi)**2 * r**2, r).real
    return E / (norm + 1e-30)
