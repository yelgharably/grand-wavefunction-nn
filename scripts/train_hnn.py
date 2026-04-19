#!/usr/bin/env python3
"""
scripts/train_hnn.py — Train the Hydrogen Neural Network
=========================================================

Loads the training dataset and trains WavefunctionNet for the specified
number of epochs, saving the best checkpoint.

Usage
-----
    python scripts/train_hnn.py
    python scripts/train_hnn.py --epochs 200 --lr 1e-3 --batch 512 --data data/hydrogen_wavefunction_data.npy
"""
import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from torch.utils.data import DataLoader
from gwnn.hnn import WavefunctionNet, WavefunctionDataset, train

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',   default='data/hydrogen_wavefunction_data.npy')
    p.add_argument('--out',    default='data/hnn.pth')
    p.add_argument('--epochs', type=int,   default=100)
    p.add_argument('--lr',     type=float, default=1e-3)
    p.add_argument('--batch',  type=int,   default=512)
    p.add_argument('--hidden', type=int,   default=256)
    p.add_argument('--emb',    type=int,   default=8)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    dataset    = WavefunctionDataset(args.data)
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True)
    print(f'Dataset: {len(dataset):,} samples, {len(dataloader)} batches/epoch')

    model = WavefunctionNet(embedding_dim=args.emb, hidden_dim=args.hidden)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {n_params:,}')

    train(model, dataloader, epochs=args.epochs, lr=args.lr,
          save_path=args.out, device=device)

if __name__ == '__main__':
    main()
