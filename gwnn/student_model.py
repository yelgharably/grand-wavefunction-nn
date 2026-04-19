"""
gwnn.student_model — Knowledge Distillation: Teacher → Student HNN
===================================================================

Implements model compression via knowledge distillation (Hinton et al., 2015).

The idea
--------
The teacher (WavefunctionNet, 2-layer × 256 hidden) is a large, accurate
model trained on the full quantum-state dataset.  We train a smaller
student (2-layer × [128, 64]) to mimic the teacher using a **soft target**
loss that transfers not just the correct wavefunction values, but also the
teacher's confidence profile across quantum states.

Distillation loss
-----------------
  L = α · L_soft + (1 − α) · L_hard

  L_soft = T² · KL[ σ(student/T) ‖ σ(teacher/T) ]   ← soft teacher targets
  L_hard = MSE(student, true labels)                  ← supervised objective

Temperature T > 1 "softens" the teacher's distribution, making the soft
targets more informative (the relative confidences between wrong predictions
carry information about similarity between quantum states).

Why this matters for quantum wavefunctions
------------------------------------------
The teacher has learned implicit structure across quantum states (e.g.
the 2p_x and 2p_y states are related by a rotation; 3d states have
similar radial envelopes).  Distillation transfers this relational knowledge
to the smaller student, which could not learn it as reliably from labels alone.

References
----------
Hinton, Vinyals & Dean (2015). "Distilling the Knowledge in a Neural Network."
Elgharably, Y. (2025). Thesis Section on Knowledge Distillation.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .hnn import WavefunctionNet, WavefunctionDataset, generate_nlm_combinations


# ── Student architecture ──────────────────────────────────────────────────────

class StudentWavefunctionNet(nn.Module):
    """
    Compact student model — half the capacity of the teacher.

    Architecture:
        Embedding(30, embedding_dim)           — shared quantum-state lookup
        Linear(3 + embedding_dim, hidden[0])   → Tanh
        Linear(hidden[0], hidden[1])           → Tanh
        Linear(hidden[1], 2)                   → [ψ_real, ψ_imag]

    Parameters
    ----------
    embedding_dim : size of quantum-state embedding (default 8, same as teacher)
    hidden_dims   : widths of the two hidden layers (default [128, 64])
                    Compare to teacher: [256, 256] — ~4× fewer parameters.
    """

    def __init__(self, embedding_dim: int = 8, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.embedding = nn.Embedding(num_embeddings=30, embedding_dim=embedding_dim)
        self.net = nn.Sequential(
            nn.Linear(3 + embedding_dim, hidden_dims[0]),
            nn.Tanh(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.Tanh(),
            nn.Linear(hidden_dims[1], 2)   # [ψ_real, ψ_imag]
        )

    def forward(self, coords: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(idx)
        x   = torch.cat([coords, emb], dim=-1)
        return self.net(x)


# ── Distillation loss ─────────────────────────────────────────────────────────

def distillation_loss(student_out: torch.Tensor,
                      teacher_out: torch.Tensor,
                      labels: torch.Tensor,
                      alpha: float = 0.5,
                      temperature: float = 3.0) -> torch.Tensor:
    """
    Combined soft + hard distillation loss for wavefunction prediction.

    Parameters
    ----------
    student_out : (B, 2) — student predictions [ψ_real, ψ_imag]
    teacher_out : (B, 2) — teacher predictions (treated as soft targets)
    labels      : (B, 2) — true wavefunction values (hard targets)
    alpha       : weight on soft loss (0 = pure supervised, 1 = pure distillation)
    temperature : T > 1 softens the target distribution

    Returns
    -------
    loss : scalar tensor
    """
    # Soft loss: student learns to match the teacher's output distribution.
    # KL divergence after temperature scaling; T² rescales gradient magnitude.
    soft_loss = F.kl_div(
        F.log_softmax(student_out / temperature, dim=1),
        F.softmax(teacher_out  / temperature, dim=1),
        reduction="batchmean"
    ) * (temperature ** 2)

    # Hard loss: student also matches the ground-truth labels directly.
    hard_loss = F.mse_loss(student_out, labels)

    return alpha * soft_loss + (1.0 - alpha) * hard_loss


# ── Training ──────────────────────────────────────────────────────────────────

def train_student(teacher_model: WavefunctionNet,
                  student_model: StudentWavefunctionNet,
                  dataloader: DataLoader,
                  epochs: int = 50,
                  lr: float = 1e-3,
                  alpha: float = 0.5,
                  temperature: float = 3.0,
                  save_path: str = "student_hnn.pth",
                  device: str = "cpu") -> list:
    """
    Train the student network using knowledge distillation from the teacher.

    The teacher is frozen (eval mode, no gradients) — it acts purely as a
    soft-label provider.  Only the student is updated.

    Parameters
    ----------
    teacher_model : pretrained WavefunctionNet (frozen)
    student_model : StudentWavefunctionNet (trainable)
    dataloader    : DataLoader yielding (coords, idx, labels)
    epochs        : training epochs
    lr            : Adam learning rate
    alpha         : soft/hard loss blend (0.5 = equal weight)
    temperature   : distillation temperature T (3.0 is a common default)
    save_path     : checkpoint path for student
    device        : "cpu" or "cuda"

    Returns
    -------
    loss_history : list of per-epoch average distillation losses
    """
    teacher_model = teacher_model.to(device).eval()  # Freeze teacher
    student_model = student_model.to(device)

    optimizer    = optim.Adam(student_model.parameters(), lr=lr)
    loss_history = []

    # Resume from checkpoint if it exists
    if os.path.exists(save_path):
        student_model.load_state_dict(torch.load(save_path, map_location=device))
        print(f"Resumed student from {save_path}")

    for epoch in tqdm(range(1, epochs + 1), desc="Distilling"):
        student_model.train()
        epoch_loss = 0.0

        for coords, idx, labels in dataloader:
            coords, idx, labels = (coords.to(device),
                                   idx.to(device),
                                   labels.to(device))

            # Teacher inference (no gradient — teacher is frozen)
            with torch.no_grad():
                teacher_out = teacher_model(coords, idx)

            student_out = student_model(coords, idx)

            loss = distillation_loss(student_out, teacher_out, labels,
                                     alpha=alpha, temperature=temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(dataloader)
        loss_history.append(avg)

    torch.save(student_model.state_dict(), save_path)
    print(f"Student model saved to {save_path}")
    return loss_history
