"""
gwnn.mbp_module — Many-Body Physics (MBP) Graph Module
=======================================================

The MBP module treats a quantum many-body system as a **graph**:

  Nodes  = electrons (or atoms) each described by a feature vector
           (position, atomic number, spin, orbital occupancy, …)
  Edges  = physical interactions (Coulomb repulsion, hopping terms)
           encoded in an adjacency matrix A_{ij}

Graph convolutional layers iteratively mix each node's features with
those of its neighbours, allowing the network to build up a
many-body representation that respects the relational structure of the
quantum system.

Architecture
------------
  node_features (B, N, d_in)
       ↓  [Linear embed → d_hid]
  x    (B, N, d_hid)
       ↓  [GraphConvLayer × num_conv_layers]
  x    (B, N, d_hid)
       ↓  [mean pool over atoms]
  x    (B, d_hid)
       ↓  [FC → FC]
  global_vector (B, global_output_dim=32)

This output (32-dim global descriptor) is concatenated with the HNN
output inside GrandWavefunctionNet.

Physical motivation
-------------------
In the thesis, the MBP module is designed to capture the many-body
corrections to the single-electron picture provided by the HNN.
It learns to encode the DFT/CI/CC correlation effects into a compact
latent vector that modulates the wavefunction prediction.

References
----------
Elgharably, Y. (2025). Thesis Fig. I.4 — MBP architecture.
Kipf & Welling (2017). "Semi-Supervised Classification with GCNs."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """
    Single graph convolutional layer: aggregates neighbour features then projects.

    Operation:
        h_i^{l+1} = ReLU( W · (Σ_j A_{ij} h_j^l) )

    where A is the (row-normalised) adjacency matrix.  The batch-matrix-multiply
    torch.bmm(adj, x) performs the neighbourhood aggregation for all nodes
    and all batch elements simultaneously.

    Parameters
    ----------
    in_features  : dimensionality of input node features
    out_features : dimensionality of output node features
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x   : (B, N, in_features)  — node feature matrix
        adj : (B, N, N)            — adjacency/interaction matrix
              (should be row-normalised: Σ_j A_{ij} = 1 for stability)

        Returns
        -------
        out : (B, N, out_features)
        """
        # Aggregate neighbour features: each node receives a weighted sum
        # of its neighbours' feature vectors, weighted by A_{ij}.
        neighbor_features = torch.bmm(adj, x)      # (B, N, in_features)

        # Linear projection + ReLU nonlinearity
        out = self.linear(neighbor_features)        # (B, N, out_features)
        return F.relu(out)


class ManyBodyGraphModule(nn.Module):
    """
    Many-Body Physics module: graph neural network → global system descriptor.

    Takes a graph representation of a quantum system and produces a
    fixed-size global feature vector capturing many-body correlations.

    Parameters
    ----------
    node_feature_dim  : dimension of raw node (electron/atom) features (default 16)
    hidden_dim        : width of graph conv layers (default 64)
    num_conv_layers   : depth of message-passing (default 4)
    global_output_dim : dimension of output global descriptor (default 32,
                        matched by GrandWavefunctionNet fusion layer)
    """

    def __init__(self,
                 node_feature_dim: int = 16,
                 hidden_dim: int = 64,
                 num_conv_layers: int = 4,
                 global_output_dim: int = 32):
        super().__init__()

        # ── Node embedding ────────────────────────────────────────────────
        # Project raw node features into the hidden space before graph convs.
        self.node_embed = nn.Linear(node_feature_dim, hidden_dim)

        # ── Graph convolutional layers ────────────────────────────────────
        # Stack of message-passing layers; each pass propagates information
        # one hop further, so with 4 layers each node "sees" up to 4-hop
        # neighbours (analogous to correlated many-body interactions).
        self.conv_layers = nn.ModuleList([
            GraphConvLayer(hidden_dim, hidden_dim)
            for _ in range(num_conv_layers)
        ])

        # ── Global readout MLP ────────────────────────────────────────────
        # After graph convolutions, mean-pool over atoms to get a
        # permutation-invariant global descriptor (important for quantum
        # systems where electron labels are arbitrary).
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, global_output_dim)

    def forward(self,
                node_features: torch.Tensor,
                adjacency: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        node_features : (B, N, node_feature_dim)  — per-atom/electron features
        adjacency     : (B, N, N)                 — interaction matrix

        Returns
        -------
        global_vector : (B, global_output_dim)    — 32-dim system descriptor
        """
        # ── Embed nodes ───────────────────────────────────────────────────
        x = F.relu(self.node_embed(node_features))   # (B, N, hidden_dim)

        # ── Message passing ───────────────────────────────────────────────
        # Iteratively mix each atom's features with its neighbours'.
        # After k layers, x encodes k-body correlations.
        for conv in self.conv_layers:
            x = conv(x, adjacency)                   # (B, N, hidden_dim)

        # ── Permutation-invariant pooling ─────────────────────────────────
        # Mean over the atom/electron dimension → global representation.
        # Mean pooling is permutation invariant, which is physically correct
        # since electrons are identical (indistinguishable) particles.
        x_pool = x.mean(dim=1)                       # (B, hidden_dim)

        # ── Global readout ────────────────────────────────────────────────
        h             = F.relu(self.fc1(x_pool))     # (B, hidden_dim)
        global_vector = self.fc2(h)                  # (B, global_output_dim)

        return global_vector
