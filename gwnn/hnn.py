"""
gwnn.hnn — Hydrogen Neural Network (HNN)
=========================================

The HNN is the single-particle branch of the GWNN.  It learns to predict
hydrogen wavefunctions ψ_{nlm}(x, y, z) for all quantum states n=1..4,
l=0..n-1, m=-l..l (30 states total) from a shared network conditioned
on quantum numbers via a learnable embedding.

Key design choices
------------------
1. **Quantum-number embedding**: Rather than one-hot encoding or treating
   (n, l, m) as raw floats, each unique (n, l, m) triplet is mapped to a
   learnable `embedding_dim`-dimensional vector.  This lets the network
   discover structure in the space of quantum states (e.g. states with the
   same l share angular momentum structure).

2. **Tanh activations**: Wavefunctions have sign changes (nodes) that ReLU
   would suppress.  Tanh is symmetric around 0 and naturally represents
   both positive and negative wavefunction values.

3. **Dual output**: Two output neurons predict (ψ_real, ψ_imag), enabling
   the network to represent complex-valued wavefunctions including states
   with m ≠ 0 which have non-trivial phase structure.

4. **Physics-informed loss**: Training uses a combination of:
   - MSE loss on (ψ_real, ψ_imag) values
   - Optional Schrödinger residual loss: ‖Ĥψ − Eψ‖²
   - Optional normalization loss: (∫|ψ|² dV − 1)²

Data generation
---------------
Training data is a hybrid of:
  * Uniform grid samples (cover all of space)
  * QMC rejection samples (concentrate on high-|ψ|² regions)
This hybrid approach (50/50 split) prevents the network from ignoring
the tails of the wavefunction while still capturing nodal structure.

References
----------
Elgharably, Y. (2025). Thesis Fig. I.3 — HNN architecture.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.special import sph_harm, factorial, eval_genlaguerre
from tqdm import tqdm


# ── Quantum-number helpers ────────────────────────────────────────────────────

def generate_nlm_combinations():
    """
    Return the ordered list of all valid (n, l, m) quantum number triplets
    for hydrogen with n = 1..4.

    The index in this list is used as the embedding lookup key.
    Total: 1 + 4 + 9 + 16 = 30 states.

    Returns
    -------
    list of (n, l, m) tuples in lexicographic order
    """
    return [
        (n, l, m)
        for n in range(1, 5)      # principal quantum number n = 1, 2, 3, 4
        for l in range(n)          # angular momentum l = 0 .. n-1
        for m in range(-l, l + 1)  # magnetic quantum number m = -l .. l
    ]


# ── Physics: analytical hydrogen wavefunctions ───────────────────────────────

a0 = 1.0   # Bohr radius = 1 in atomic units

def radial_wavefunction(n: int, l: int, r: np.ndarray) -> np.ndarray:
    """
    Radial part R_{nl}(r) of the hydrogen wavefunction.

    R_{nl}(r) = N_{nl} · ρ^l · exp(−ρ/2) · L_{n-l-1}^{2l+1}(ρ)

    where ρ = 2r/(n·a₀) and L is the associated Laguerre polynomial.

    Parameters
    ----------
    n, l : quantum numbers (n ≥ 1, 0 ≤ l < n)
    r    : radial distance in Bohr radii (a₀ = 1)
    """
    rho = 2 * r / (n * a0)
    norm = np.sqrt((2 / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    laguerre = eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    return norm * (rho**l) * np.exp(-rho / 2) * laguerre


def psi_func(x, y, z, n: int, l: int, m: int, eps: float = 1e-10):
    """
    Full complex hydrogen wavefunction ψ_{nlm}(x, y, z) in Cartesian coordinates.

    ψ_{nlm} = R_{nl}(r) · Y_l^m(θ, φ)

    where Y_l^m are the complex spherical harmonics.

    Parameters
    ----------
    x, y, z : Cartesian coordinates (Bohr radii)
    n, l, m  : quantum numbers
    eps      : small value to avoid r=0 singularity

    Returns
    -------
    psi_real, psi_imag : real and imaginary parts of ψ
    """
    r     = np.sqrt(x**2 + y**2 + z**2) + eps
    theta = np.arctan2(y, x)      # azimuthal angle φ in scipy convention
    phi   = np.arccos(z / r)      # polar angle θ

    R      = radial_wavefunction(n, l, r)
    Y      = sph_harm(m, l, theta, phi)  # scipy: sph_harm(m, l, phi_angle, theta_angle)

    psi = R * Y
    return psi.real, psi.imag


# ── Dataset ───────────────────────────────────────────────────────────────────

class WavefunctionDataset(Dataset):
    """
    PyTorch Dataset wrapping a saved .npy wavefunction dataset.

    Expected file format: each row is
        [x, y, z, n, l, m, ψ_real, ψ_imag]
    so shape (N_samples, 8).

    The (n, l, m) triplet is converted to a single integer index via
    `generate_nlm_combinations()` for use in the embedding layer.
    """

    def __init__(self, data_path: str):
        data = np.load(data_path)

        self.coords = torch.tensor(data[:, :3], dtype=torch.float32)   # (N, 3)
        nlm_raw     = data[:, 3:6].astype(int)                          # (N, 3)
        self.labels = torch.tensor(data[:, 6:], dtype=torch.float32)   # (N, 2)

        # Map each (n, l, m) → integer index 0..29
        nlm_list = generate_nlm_combinations()
        self.idx = torch.tensor(
            [nlm_list.index(tuple(row)) for row in nlm_raw],
            dtype=torch.long
        )

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        return self.coords[i], self.idx[i], self.labels[i]


# ── Model ─────────────────────────────────────────────────────────────────────

class WavefunctionNet(nn.Module):
    """
    Hydrogen Neural Network (HNN) — teacher model.

    Maps (x, y, z) + quantum-state index → (ψ_real, ψ_imag).

    Architecture:
        Embedding(30, embedding_dim)      — quantum-state lookup
        Linear(3 + embedding_dim, hidden) → Tanh
        Linear(hidden, hidden)            → Tanh
        Linear(hidden, 2)                 → [ψ_real, ψ_imag]

    Parameters
    ----------
    embedding_dim : size of per-state embedding vector (default 8)
    hidden_dim    : width of hidden layers (default 256)
    """

    def __init__(self, embedding_dim: int = 8, hidden_dim: int = 256):
        super().__init__()
        # Learnable embedding for each of the 30 hydrogen quantum states
        self.embedding = nn.Embedding(num_embeddings=30, embedding_dim=embedding_dim)
        self.net = nn.Sequential(
            nn.Linear(3 + embedding_dim, hidden_dim),
            nn.Tanh(),   # Tanh chosen for sign-preserving nonlinearity
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)  # [ψ_real, ψ_imag]
        )

    def forward(self, coords: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        coords : (B, 3) — Cartesian positions (x, y, z)
        idx    : (B,)   — quantum-state index (0..29)

        Returns
        -------
        psi : (B, 2) — [ψ_real, ψ_imag]
        """
        emb = self.embedding(idx)              # (B, embedding_dim)
        x   = torch.cat([coords, emb], dim=-1) # (B, 3 + embedding_dim)
        return self.net(x)


# ── Physics-informed loss functions ──────────────────────────────────────────

def normalization_loss(psi_real: torch.Tensor,
                       psi_imag: torch.Tensor,
                       volume_element: float = 1.0) -> torch.Tensor:
    """
    Enforce wavefunction normalization ∫|ψ|² dV = 1.

    Loss = (Σ_i |ψ_i|² · ΔV − 1)²

    A large normalization loss indicates the network has drifted away from
    a physically valid wavefunction amplitude.

    Parameters
    ----------
    psi_real, psi_imag : (B,) — real and imaginary wavefunction values
    volume_element      : grid spacing ΔV (set to 1 for dimensionless loss)
    """
    psi_sq = psi_real**2 + psi_imag**2           # |ψ|²
    integral = torch.sum(psi_sq) * volume_element  # ≈ ∫|ψ|² dV
    return (integral - 1.0) ** 2                   # penalty if not normalised


def schrodinger_loss(model: nn.Module,
                     coords: torch.Tensor,
                     quantum_state_index: torch.Tensor,
                     energy_levels: torch.Tensor) -> torch.Tensor:
    """
    Physics-informed Schrödinger residual loss.

    Enforces Ĥψ = Eψ where Ĥ = −½∇² + V(r), V(r) = −1/r (hydrogen).

    Loss = ‖Ĥψ_real − E·ψ_real‖² + ‖Ĥψ_imag − E·ψ_imag‖²

    Using autograd to compute ∇²ψ means this is a true PDE loss —
    the network is penalised for violating the Schrödinger equation,
    not just for mismatch with training labels.

    Parameters
    ----------
    model              : WavefunctionNet instance
    coords             : (B, 3) — requires_grad will be enabled internally
    quantum_state_index: (B,) — state indices
    energy_levels      : (30,) — hydrogen energy eigenvalues Eₙ = −1/(2n²) a.u.
    """
    coords = coords.detach().requires_grad_(True)

    psi      = model(coords, quantum_state_index)   # (B, 2)
    psi_real = psi[:, 0]
    psi_imag = psi[:, 1]

    # First derivatives ∂ψ/∂x, ∂ψ/∂y, ∂ψ/∂z
    grad_r = torch.autograd.grad(psi_real, coords,
                                  grad_outputs=torch.ones_like(psi_real),
                                  create_graph=True)[0]    # (B, 3)
    grad_i = torch.autograd.grad(psi_imag, coords,
                                  grad_outputs=torch.ones_like(psi_imag),
                                  create_graph=True)[0]

    # Laplacian ∇²ψ = Σ_k ∂²ψ/∂x_k²
    lap_r = torch.zeros_like(psi_real)
    lap_i = torch.zeros_like(psi_imag)
    for k in range(3):
        lap_r += torch.autograd.grad(grad_r[:, k], coords,
                                      grad_outputs=torch.ones_like(grad_r[:, k]),
                                      create_graph=True)[0][:, k]
        lap_i += torch.autograd.grad(grad_i[:, k], coords,
                                      grad_outputs=torch.ones_like(grad_i[:, k]),
                                      create_graph=True)[0][:, k]

    # Coulomb potential V = −1/r
    r = torch.norm(coords, dim=1) + 1e-10     # avoid r = 0
    V = -1.0 / r

    # Hamiltonian: Ĥψ = −½∇²ψ + Vψ
    H_psi_r = -0.5 * lap_r + V * psi_real
    H_psi_i = -0.5 * lap_i + V * psi_imag

    # Target energy for each sample
    E = energy_levels[quantum_state_index]    # (B,)

    return (torch.mean((H_psi_r - E * psi_real)**2) +
            torch.mean((H_psi_i - E * psi_imag)**2))


# ── Training loop ─────────────────────────────────────────────────────────────

def train(model: WavefunctionNet,
          dataloader: DataLoader,
          epochs: int = 100,
          lr: float = 1e-3,
          save_path: str = "hnn.pth",
          device: str = "cpu") -> list:
    """
    Train the HNN with MSE loss on wavefunction values.

    Parameters
    ----------
    model      : WavefunctionNet
    dataloader : DataLoader yielding (coords, idx, labels) batches
    epochs     : number of training epochs
    lr         : Adam learning rate
    save_path  : where to save the best checkpoint
    device     : "cpu" or "cuda"

    Returns
    -------
    loss_history : list of per-epoch average MSE losses
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    for epoch in tqdm(range(1, epochs + 1), desc="Training HNN"):
        model.train()
        epoch_loss = 0.0

        for coords, idx, labels in dataloader:
            coords, idx, labels = (coords.to(device),
                                   idx.to(device),
                                   labels.to(device))

            psi_pred = model(coords, idx)          # (B, 2)
            loss     = F.mse_loss(psi_pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(dataloader)
        loss_history.append(avg)

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    return loss_history
