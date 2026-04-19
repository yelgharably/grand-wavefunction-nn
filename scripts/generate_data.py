#!/usr/bin/env python3
"""
scripts/generate_data.py — Build the full HNN training dataset
==============================================================

Generates a hybrid QMC + uniform dataset for all hydrogen quantum states
with n ≤ n_max (default 4 → 30 states) and saves to data/.

Usage
-----
    python scripts/generate_data.py
    python scripts/generate_data.py --n_max 2 --n_uniform 2000 --n_qmc 2000
"""
import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from qmc.qmc_sampler import generate_hybrid_dataset

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_max',      type=int,   default=4,     help='Max principal quantum number')
    p.add_argument('--n_uniform',  type=int,   default=5000,  help='Uniform samples per state')
    p.add_argument('--n_qmc',      type=int,   default=5000,  help='QMC samples per state')
    p.add_argument('--grid_extent',type=float, default=10.0,  help='Grid extent in Bohr radii')
    p.add_argument('--out',        type=str,   default='data/hydrogen_wavefunction_data.npy')
    args = p.parse_args()

    os.makedirs('data', exist_ok=True)
    generate_hybrid_dataset(
        n_uniform_per_state = args.n_uniform,
        n_qmc_per_state     = args.n_qmc,
        grid_extent         = args.grid_extent,
        n_max               = args.n_max,
        save_path           = args.out,
    )

if __name__ == '__main__':
    main()
