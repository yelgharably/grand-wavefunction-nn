# Grand Wavefunction Neural Network (GWNN)

> **Honors Thesis — University of Delaware, 2025**
> Youssef El Gharably · Advisor: [Advisor Name]

A neural network architecture that unifies **Hartree-Fock (DFT)**, **Configuration Interaction (FCI/CC)**, and **Quantum Monte Carlo (QMC)** into a single differentiable model for predicting many-body quantum wavefunctions.

---

## Overview

Solving the many-body Schrödinger equation is the central challenge of quantum chemistry and condensed matter physics. Existing methods each capture different aspects of the problem:

| Method | Strength | Limitation |
|--------|----------|------------|
| DFT / HF | Fast, mean-field | Misses electron correlation |
| FCI / CC | Exact (in principle) | Exponential cost |
| QMC | Captures correlations | Expensive, approximate |

The **Grand Wavefunction Neural Network (GWNN)** learns to synthesize all three approaches:

```
Local input (x,y,z, n,l,m)  →  [HNN]  →  ψ_H (single-particle)  ─┐
                                                                     ├→ [Fusion MLP] → ψ_out, E_out
Global graph (atoms/edges)   →  [MBP]  →  ψ_MB (many-body)      ──┘
```

---

## Architecture

### 1. Hydrogen Neural Network (HNN)
*File: `gwnn/hnn.py`*

The single-particle branch.  A compact MLP conditioned on quantum numbers (n, l, m) via a **learnable embedding** — one vector per orbital.  Trained on analytically known hydrogen wavefunctions ψ_{nlm} for all states with n = 1–4 (30 states total).

- Input: (x, y, z) + quantum-state embedding
- Activations: **Tanh** (preserves sign changes / nodal structure)
- Output: (ψ_real, ψ_imag) — complex wavefunction

<img src="figures/architecture/003.png" width="600" alt="HNN architecture"/>

### 2. Many-Body Physics Module (MBP)
*File: `gwnn/mbp_module.py`*

Treats the quantum system as a **graph** — atoms as nodes, interactions as edges — and uses graph convolutional layers to build up many-body correlations through iterative message passing.

- 4 graph convolutional layers (each sees one more hop of neighbours)
- **Mean pooling** over atoms → permutation-invariant global descriptor
- Output: 32-dimensional system feature vector

<img src="figures/architecture/004.png" width="600" alt="MBP architecture"/>

### 3. Grand Wavefunction Net (GWNN)
*File: `gwnn/gwnn_module.py`*

Fuses the HNN and MBP outputs through a shared MLP with two output heads:
- **Wavefunction head** → (ψ_real, ψ_imag)
- **Energy head** → predicted energy eigenvalue E

<img src="figures/architecture/005.png" width="600" alt="GWNN fusion architecture"/>

### 4. Student Model (Knowledge Distillation)
*File: `gwnn/student_model.py`*

A compressed version of the HNN (4× fewer parameters) trained via **knowledge distillation** — learns to match both the ground-truth labels *and* the teacher model's soft output distribution at temperature T=3.

---

## Key Results

### QMC Hybrid Sampling — Training Data
The training dataset uses a 50/50 hybrid of uniform grid samples and QMC rejection samples weighted by |ψ_{nlm}|².

<p float="left">
  <img src="figures/results/qmc_1s.png" width="180"/>
  <img src="figures/results/qmc_2s.png" width="180"/>
  <img src="figures/results/qmc_2p0.png" width="180"/>
  <img src="figures/results/qmc_3d0.png" width="180"/>
</p>
*QMC probability density samples for 1s, 2s, 2p₀, 3d₀ states*

### HNN Wavefunction Predictions
The trained HNN accurately reproduces all 30 hydrogen wavefunctions.

<p float="left">
  <img src="figures/results/combined_100.png" width="200"/>
  <img src="figures/results/combined_210.png" width="200"/>
  <img src="figures/results/combined_320.png" width="200"/>
</p>
*NN prediction vs. analytical: 1s, 2p₀, 3d₀ states*

### Training Evolution
<p float="left">
  <img src="figures/training_evolution/epoch_001.png" width="200"/>
  <img src="figures/training_evolution/epoch_010.png" width="200"/>
  <img src="figures/training_evolution/epoch_100.png" width="200"/>
</p>
*Wavefunction slice plots at epoch 1, 10, and 100 — network converges to correct nodal structure*

### Fourier-Spherical Ansatz Fits
Parametric fitting of ψ_{nlm} using a damped-sinusoid radial basis × spherical harmonics:

<p float="left">
  <img src="figures/results/fit_n1_l0_m0.png" width="190"/>
  <img src="figures/results/fit_n2_l0_m0.png" width="190"/>
  <img src="figures/results/fit_n2_l1_m0.png" width="190"/>
  <img src="figures/results/fit_n3_l2_m0.png" width="190"/>
</p>

---

## Repository Structure

```
grand-wavefunction-nn/
├── gwnn/
│   ├── __init__.py
│   ├── gwnn_module.py      # Grand Wavefunction Net (HNN + MBP fusion)
│   ├── mbp_module.py       # Many-Body Physics graph module
│   ├── hnn.py              # Hydrogen Neural Network + physics-informed losses
│   ├── student_model.py    # Knowledge distillation: teacher → student
│   └── fourier_fit.py      # Fourier-spherical parametric ansatz
│
├── qmc/
│   ├── __init__.py
│   └── qmc_sampler.py      # Metropolis-Hastings sampler ∝ |ψ_{nlm}|²
│
├── physics/
│   ├── __init__.py
│   ├── operators.py        # T̂ = −½∇², V̂ = −Z/r, ⟨E⟩ evaluation
│   └── numeric.py          # Finite-difference Laplacian, gradient
│
├── notebooks/
│   └── demo.ipynb          # Interactive walkthrough: sample → train → evaluate
│
├── figures/
│   ├── architecture/       # Architecture diagrams from thesis
│   ├── results/            # Wavefunction fits and QMC density plots
│   └── training_evolution/ # Epoch-by-epoch convergence visualisations
│
├── docs/
│   ├── thesis.pdf          # Full 101-page honors thesis
│   └── defense_slides.pdf  # Defense presentation slides
│
├── data/                   # (gitignored: large .npy datasets)
│   └── sample_states/      # Small example .npy files for quick testing
│
├── scripts/
│   ├── generate_data.py    # Build training dataset (all n=1..4 states)
│   ├── train_hnn.py        # Train the HNN from scratch
│   └── evaluate.py         # Error analysis across all quantum states
│
├── requirements.txt
└── setup.py
```

---

## Installation

```bash
git clone https://github.com/yelgharably/grand-wavefunction-nn.git
cd grand-wavefunction-nn
pip install -e .
```

**Dependencies:** PyTorch, NumPy, SciPy, Matplotlib, tqdm, pandas

---

## Quick Start

```python
from gwnn.hnn import WavefunctionNet, psi_func
import torch, numpy as np

# Load a pretrained HNN
model = WavefunctionNet(embedding_dim=8, hidden_dim=256)
model.load_state_dict(torch.load('data/hnn.pth', map_location='cpu'))
model.eval()

# Predict ψ at a point in the 2p₀ orbital (n=2, l=1, m=0)
x = torch.tensor([[1.0, 0.0, 2.0]])   # (x, y, z) in Bohr radii
idx = torch.tensor([4])                # index of (2, 1, 0) in nlm list

with torch.no_grad():
    psi = model(x, idx)               # shape (1, 2) = [ψ_real, ψ_imag]

# Compare to analytical
psi_r, psi_i = psi_func(1.0, 0.0, 2.0, n=2, l=1, m=0)
print(f'HNN:        ψ = {psi[0,0]:.5f} + {psi[0,1]:.5f}i')
print(f'Analytical: ψ = {psi_r:.5f} + {psi_i:.5f}i')
```

### Run the notebook demo
```bash
cd notebooks
jupyter notebook demo.ipynb
```

### Generate a dataset from scratch
```bash
python scripts/generate_data.py --n_max 4 --n_uniform 5000 --n_qmc 5000
```

### Train the HNN
```bash
python scripts/train_hnn.py --epochs 200 --lr 1e-3 --batch_size 512
```

---

## Theory Background

### The NEGF-Inspired Approach

The GWNN draws conceptual inspiration from transport physics: just as the Non-Equilibrium Green's Function (NEGF) method separates the device region from the leads, the GWNN separates the **single-particle** contribution (HNN, analogous to the device Hamiltonian) from the **many-body corrections** (MBP, analogous to lead self-energies).

### Hydrogen Wavefunction

ψ_{nlm}(r, θ, φ) = R_{nl}(r) · Y_l^m(θ, φ)

where R_{nl} is the normalised Laguerre-polynomial radial function and Y_l^m are complex spherical harmonics.  Energy eigenvalues: E_n = −1/(2n²) Hartree.

### QMC Metropolis Sampling

Points are drawn from p(x) ∝ |ψ(x)|² via the Metropolis-Hastings algorithm:
- Propose: x' = x + δ,  δ ~ N(0, σ)
- Accept with probability min(1, |ψ(x')|²/|ψ(x)|²)

This concentrates training data where the wavefunction has large amplitude.

### Schrödinger Residual Loss

L_physics = ‖Ĥψ − Eψ‖² = ‖(−½∇² − 1/r)ψ − Eψ‖²

Computed via automatic differentiation through the network; penalises predictions that violate the Schrödinger equation.

### Fourier-Spherical Ansatz

R_fourier(r) = Σ_{k} A_k · sin(ω_k · r + φ_k) · e^{−γ_k r}

Parametric approximation to the exact radial functions, fit by nonlinear least squares.

---

## Publications / Documents

| Document | Description |
|----------|-------------|
| [`docs/thesis.pdf`](docs/thesis.pdf) | Full 101-page honors thesis with complete methodology, results, and analysis |
| [`docs/defense_slides.pdf`](docs/defense_slides.pdf) | Defense presentation (April 2025) |

---

## References

1. Elgharably, Y. (2025). *Grand Wavefunction Neural Network for Many-Body Quantum Systems.* Honors Thesis, Franklin and Marshall College.
2. Pfau, D. et al. (2020). *Ab initio solution of the many-electron Schrödinger equation with deep neural networks.* Phys. Rev. Research 2, 033429.
3. Hermann, J. et al. (2020). *Deep-neural-network solution of the electronic Schrödinger equation.* Nature Chemistry 12, 891–897.
4. Hinton, G., Vinyals, O. & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* NIPS Workshop.
5. Metropolis, N. et al. (1953). *Equation of State Calculations by Fast Computing Machines.* J. Chem. Phys. 21, 1087.
6. Kipf, T. & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
