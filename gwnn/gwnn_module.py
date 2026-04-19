"""
gwnn.gwnn_module — Grand Wavefunction Neural Network (GWNN)
===========================================================

The GWNN is the top-level model of the thesis.  It unifies two specialist
sub-networks into a single differentiable model:

  HNN  (Hydrogen Neural Network)  — captures single-particle physics.
                                     Trained on analytically known hydrogen
                                     wavefunctions ψ_{nlm}(r).
                                     Input:  (x, y, z, n, l, m)  [local view]
                                     Output: (ψ_real, ψ_imag)   — shape (B, 2)

  MBP  (Many-Body Physics module) — captures collective/many-body correlations.
                                     Encodes the electronic structure of the
                                     full system as a graph (nodes = electrons,
                                     edges = Coulomb interactions).
                                     Input:  node_features, adjacency matrix
                                     Output: global feature vector           — shape (B, 32)

A fusion MLP then combines both representations to produce:
  * ψ_out    — predicted complex wavefunction (real, imag parts)
  * E_out    — predicted total energy (scalar)

Architecture diagram
--------------------
  local_input  → [HNN]  → psi_h (B,2)  ─────┐
                                              cat → [Fusion MLP] → [ψ head] → psi_out (B,2)
  global_input → [MBP]  → psi_mb (B,32) ────┘                  → [E head]  → E_out   (B,1)

This mirrors the "Grand Neural Network" figure in the thesis (Fig. I.5).

References
----------
Elgharably, Y. (2025). "Grand Wavefunction Neural Network for Many-Body
Quantum Systems." Honors Thesis, University of Delaware.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GrandWavefunctionNet(nn.Module):
    """
    Grand Wavefunction Neural Network — top-level fusion model.

    Parameters
    ----------
    hydrogen_net     : nn.Module — pretrained or freshly initialised HNN.
                       Must accept (local_input) and return shape (B, 2).
    manybody_net     : nn.Module — MBP graph module.
                       Must accept (node_features, adjacency) and return (B, 32).
    fusion_hidden_dim: int — width of the shared fusion MLP (default 128).
    """

    def __init__(self,
                 hydrogen_net: nn.Module,
                 manybody_net: nn.Module,
                 fusion_hidden_dim: int = 128):
        super().__init__()

        self.hydrogen_net = hydrogen_net   # HNN: single-particle wavefunction
        self.manybody_net = manybody_net   # MBP: many-body correlations

        # ── Fusion layer ──────────────────────────────────────────────────
        # Concatenate HNN output (2) with MBP output (32) → 34-dimensional
        # joint representation, then project to fusion_hidden_dim.
        input_dim = 2 + 32                 # psi_h dims + global feature dims
        self.fusion_fc = nn.Linear(input_dim, fusion_hidden_dim)

        # ── Wavefunction head ─────────────────────────────────────────────
        # Predicts the complex wavefunction ψ(r) = ψ_real + i·ψ_imag.
        # Two output neurons = (real part, imaginary part).
        self.wave_fc1 = nn.Linear(fusion_hidden_dim, fusion_hidden_dim)
        self.wave_fc2 = nn.Linear(fusion_hidden_dim, 2)   # [ψ_real, ψ_imag]

        # ── Energy head ───────────────────────────────────────────────────
        # Predicts the global energy expectation value ⟨E⟩.
        # Sharing the fusion representation means the network learns
        # wavefunction and energy in a multi-task fashion.
        self.energy_fc1 = nn.Linear(fusion_hidden_dim, fusion_hidden_dim)
        self.energy_fc2 = nn.Linear(fusion_hidden_dim, 1)

    def forward(self, local_input: torch.Tensor, global_input):
        """
        Forward pass through the Grand Wavefunction Network.

        Parameters
        ----------
        local_input  : (B, 6) tensor — [x, y, z, n, l, m] per sample.
                       The first three are Cartesian coordinates; the last
                       three are quantum numbers passed to the HNN embedding.
        global_input : tuple — (node_features, adjacency) for the MBP module.
                       node_features : (B, N_atoms, node_feature_dim)
                       adjacency     : (B, N_atoms, N_atoms)

        Returns
        -------
        psi_out    : (B, 2) — predicted wavefunction [ψ_real, ψ_imag]
        energy_out : (B, 1) — predicted energy eigenvalue
        """
        # ── Step 1: Single-particle branch (HNN) ─────────────────────────
        # HNN uses quantum-number embeddings to condition the network on the
        # specific orbital (n, l, m), then predicts ψ at each point (x,y,z).
        psi_h = self.hydrogen_net(local_input)          # (B, 2)

        # ── Step 2: Many-body branch (MBP) ───────────────────────────────
        # Graph convolutions propagate information between atoms/electrons;
        # mean-pooling aggregates to a global feature vector.
        psi_mb = self.manybody_net(*global_input)        # (B, 32)

        # ── Step 3: Fusion ────────────────────────────────────────────────
        # Concatenate and project: single-particle + many-body → joint repr.
        fused = torch.cat([psi_h, psi_mb], dim=1)        # (B, 34)
        fused = F.relu(self.fusion_fc(fused))            # (B, fusion_hidden_dim)

        # ── Step 4: Wavefunction prediction ──────────────────────────────
        w       = F.relu(self.wave_fc1(fused))
        psi_out = self.wave_fc2(w)                       # (B, 2)

        # ── Step 5: Energy prediction ─────────────────────────────────────
        e          = F.relu(self.energy_fc1(fused))
        energy_out = self.energy_fc2(e)                  # (B, 1)

        return psi_out, energy_out
