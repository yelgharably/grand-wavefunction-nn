"""
gwnn — Grand Wavefunction Neural Network Package
=================================================

Core modules for the GWNN architecture:

  gwnn_module   — Grand Wavefunction Net: fuses HNN + MBP outputs
  mbp_module    — Many-Body Physics module (graph convolutional layers)
  hnn           — Hydrogen Neural Network (WavefunctionNet + training)
  student_model — Knowledge distillation: teacher → compact student network
  fourier_fit   — Fourier-spherical ansatz for parametric wavefunction fitting
"""

from .gwnn_module import GrandWavefunctionNet
from .mbp_module import ManyBodyGraphModule, GraphConvLayer
from .hnn import WavefunctionNet, WavefunctionDataset, generate_nlm_combinations

__all__ = [
    "GrandWavefunctionNet",
    "ManyBodyGraphModule",
    "GraphConvLayer",
    "WavefunctionNet",
    "WavefunctionDataset",
    "generate_nlm_combinations",
]
