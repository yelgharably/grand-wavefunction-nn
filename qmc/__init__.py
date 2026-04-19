"""
qmc — Quantum Monte Carlo Data Generation
==========================================

Provides Metropolis-sampling-based data generators for building
training datasets that are statistically weighted by |ψ|².
"""
from .qmc_sampler import QMCSampler, generate_hybrid_dataset
