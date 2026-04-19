"""
qmc.qmc_sampler — Quantum Monte Carlo Data Generator (Metropolis Algorithm)
============================================================================

Generates training data for the HNN using the **Metropolis-Hastings
algorithm** — a Markov Chain Monte Carlo method that produces samples
distributed according to a target probability density p(x) ∝ |ψ(x)|².

Why QMC sampling for training data?
-------------------------------------
Uniform grid sampling treats all of space equally, but most of the
wavefunction's probability density is concentrated near the nucleus
(for s-states) or in specific lobes (for p/d-states).  A neural network
trained only on uniform data must allocate capacity to regions where
|ψ|² ≈ 0, learning mostly noise.

QMC sampling concentrates data points where the wavefunction has large
amplitude, ensuring the network receives informative gradient signals
in the physically relevant regions.

The training dataset uses a **50/50 hybrid** of:
  * Uniform samples (ensure coverage of the whole domain / nodal planes)
  * QMC rejection samples (concentrate on high-|ψ|² regions)

Metropolis-Hastings algorithm
------------------------------
Starting from a point x, propose a new point x' = x + δ where δ ~ N(0, σ).
Accept x' with probability min(1, |ψ(x')|² / |ψ(x)|²).
After a burn-in period the chain converges to the target density p ∝ |ψ|².

Step size σ should be tuned so that the acceptance rate is ~50%.

References
----------
Metropolis et al. (1953). "Equation of State Calculations by Fast Computing Machines."
Elgharably, Y. (2025). Thesis Section on Hybrid Data Generation, Fig. I.1.
"""

import numpy as np
from scipy.special import sph_harm, factorial, eval_genlaguerre
from tqdm import tqdm


# ── Physics: exact hydrogen wavefunctions ────────────────────────────────────

a0 = 1.0   # Bohr radius (atomic units)


def _radial(n: int, l: int, r: np.ndarray) -> np.ndarray:
    """Normalised radial wavefunction R_{nl}(r) in atomic units."""
    rho  = 2 * r / (n * a0)
    norm = np.sqrt((2 / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    L    = eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    return norm * (rho**l) * np.exp(-rho / 2) * L


def psi_sq(x: np.ndarray, y: np.ndarray, z: np.ndarray,
           n: int, l: int, m: int, eps: float = 1e-10) -> np.ndarray:
    """
    Probability density |ψ_{nlm}(x, y, z)|² for hydrogen.

    Parameters
    ----------
    x, y, z : Cartesian coordinates in Bohr radii (arrays or scalars)
    n, l, m  : quantum numbers

    Returns
    -------
    prob : |ψ|² (non-negative, real)
    """
    r     = np.sqrt(x**2 + y**2 + z**2) + eps
    theta = np.arctan2(y, x)      # azimuthal angle φ
    phi   = np.arccos(z / r)      # polar angle θ
    R     = _radial(n, l, r)
    Y     = sph_harm(m, l, theta, phi)
    return R**2 * np.abs(Y)**2


# ── Sampler class ─────────────────────────────────────────────────────────────

class QMCSampler:
    """
    Metropolis-Hastings sampler for 3D hydrogen probability densities |ψ_{nlm}|².

    Parameters
    ----------
    step_size : proposal standard deviation σ (Bohr radii; ~0.5 is a good start)
    burn_in   : number of steps to discard before collecting samples
    """

    def __init__(self, step_size: float = 0.5, burn_in: int = 5000):
        self.step_size = step_size
        self.burn_in   = burn_in

    def sample(self,
               n_samples: int,
               n: int, l: int, m: int,
               start: np.ndarray = None) -> np.ndarray:
        """
        Draw n_samples points from p(x, y, z) ∝ |ψ_{nlm}|².

        Parameters
        ----------
        n_samples : number of samples to return (after burn-in)
        n, l, m   : quantum numbers of the target state
        start     : initial (x, y, z) position; defaults to (0.5, 0.5, 0.5)

        Returns
        -------
        samples : (n_samples, 3) array of (x, y, z) positions
        """
        if start is None:
            pos = np.array([0.5, 0.5, 0.5], dtype=float)
        else:
            pos = np.array(start, dtype=float)

        p_current = psi_sq(*pos, n=n, l=l, m=m)

        # ── Burn-in ───────────────────────────────────────────────────────
        # Let the chain equilibrate; discard these samples.
        for _ in range(self.burn_in):
            proposal   = pos + np.random.normal(0, self.step_size, size=3)
            p_proposal = psi_sq(*proposal, n=n, l=l, m=m)
            # Metropolis acceptance criterion
            if np.random.rand() < p_proposal / (p_current + 1e-30):
                pos       = proposal
                p_current = p_proposal

        # ── Sampling ──────────────────────────────────────────────────────
        samples    = np.empty((n_samples, 3))
        n_accepted = 0
        n_total    = 0

        with tqdm(total=n_samples,
                  desc=f"QMC n={n},l={l},m={m}", leave=False) as pbar:
            while len(samples[:n_accepted]) < n_samples:
                proposal   = pos + np.random.normal(0, self.step_size, size=3)
                p_proposal = psi_sq(*proposal, n=n, l=l, m=m)
                n_total   += 1

                if np.random.rand() < p_proposal / (p_current + 1e-30):
                    pos       = proposal
                    p_current = p_proposal
                    if n_accepted < n_samples:
                        samples[n_accepted] = pos
                        n_accepted += 1
                        pbar.update(1)

        return samples


# ── Hybrid dataset builder ────────────────────────────────────────────────────

def generate_hybrid_dataset(n_uniform_per_state: int = 5000,
                             n_qmc_per_state: int = 5000,
                             grid_extent: float = 10.0,
                             n_max: int = 4,
                             save_path: str = None) -> np.ndarray:
    """
    Build a training dataset for the HNN using the hybrid sampling strategy.

    For each (n, l, m) quantum state:
      1. Draw n_uniform_per_state points uniformly in [−R, R]³
      2. Draw n_qmc_per_state points via Metropolis sampling ∝ |ψ|²
      3. Evaluate ψ_real and ψ_imag at all points
      4. Pack into rows: [x, y, z, n, l, m, ψ_real, ψ_imag]

    Parameters
    ----------
    n_uniform_per_state : uniform samples per quantum state
    n_qmc_per_state     : QMC samples per quantum state
    grid_extent         : spatial range R (Bohr radii)
    n_max               : maximum principal quantum number
    save_path           : if provided, save dataset as .npy file

    Returns
    -------
    dataset : (N_total, 8) array
    """
    from gwnn.hnn import generate_nlm_combinations, psi_func  # avoid circular import
    sampler = QMCSampler(step_size=0.5, burn_in=5000)
    states  = generate_nlm_combinations()[:sum((2*l+1) for n in range(1, n_max+1) for l in range(n))]
    rows    = []

    for (n, l, m) in tqdm(states, desc="Building dataset"):
        # ── Uniform samples ───────────────────────────────────────────────
        uni = np.random.uniform(-grid_extent, grid_extent, (n_uniform_per_state, 3))

        # ── QMC samples ───────────────────────────────────────────────────
        qmc = sampler.sample(n_qmc_per_state, n=n, l=l, m=m)

        all_pts = np.vstack([uni, qmc])             # (N_u + N_q, 3)

        # ── Evaluate wavefunction ─────────────────────────────────────────
        psi_r, psi_i = psi_func(all_pts[:, 0], all_pts[:, 1], all_pts[:, 2], n, l, m)

        # ── Pack into dataset rows ────────────────────────────────────────
        nlm_col = np.full((len(all_pts), 3), [n, l, m])
        block   = np.hstack([all_pts, nlm_col, psi_r[:, None], psi_i[:, None]])
        rows.append(block)

    dataset = np.vstack(rows)

    if save_path:
        np.save(save_path, dataset)
        print(f"Dataset saved to {save_path}  shape: {dataset.shape}")

    return dataset
