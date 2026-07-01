"""Comprehensive evaluation of trained models on the held-out test set.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --fno-checkpoint checkpoints/fno_mixed_m32_n3000/checkpoint_epoch_300.pt --n-modes 32
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fno.data.dataset import BurgersDataset
from fno.data.transforms import UnitGaussianNormalizer
from fno.data.generator import _sample_gaussian_random_field
from fno.models.fno1d import FNO1d
from fno.models.mlp import MLP
from fno.solvers.burgers_1d import Burgers1DSolver
from fno.training.metrics import relative_l2_error

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

N_GRID  = 64
NU      = 0.01
T_END   = 1.0
N_STEPS = 50


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',            type=Path, default=Path('data/burgers.npz'))
    parser.add_argument('--fno-checkpoint',  type=Path, default=Path('checkpoints/fno_mixed/checkpoint_epoch_300.pt'))
    parser.add_argument('--mlp-checkpoint',  type=Path, default=Path('checkpoints/mlp_single/checkpoint_epoch_100.pt'))
    parser.add_argument('--n-modes',         type=int,  default=16,
                        help='Must match the n_modes used when training the FNO checkpoint.')
    parser.add_argument('--seed',            type=int,  default=42)
    parser.add_argument('--n-timing-trials', type=int,  default=100)
    return parser.parse_args()


def get_test_indices(n, seed):
    torch.manual_seed(seed)
    indices = torch.randperm(n).tolist()
    n_train = int(0.8 * n)
    n_val   = int(0.1 * n)
    return indices[n_train + n_val:]


def load_fno(path, n_modes):
    checkpoint = torch.load(path, map_location='cpu')
    model = FNO1d(n_modes=n_modes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def load_mlp(path):
    checkpoint = torch.load(path, map_location='cpu')
    model = MLP(n_grid=N_GRID)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def evaluate_on_test_set(model, data_path, test_indices, use_unit_norm):
    norm = UnitGaussianNormalizer() if use_unit_norm else None
    dataset = BurgersDataset(data_path, normalizer_u0=norm, normalizer_u_T=norm)
    loader  = DataLoader(Subset(dataset, test_indices), batch_size=32)

    total_error = 0.0
    n_batches   = 0
    with torch.no_grad():
        for u0, u_T in loader:
            try:
                pred = model(u0)
                total_error += relative_l2_error(pred, u_T).item()
                n_batches += 1
            except RuntimeError:
                return float('nan')
    return total_error / n_batches


def time_per_sample_fno(model, n_trials):
    norm = UnitGaussianNormalizer()
    rng  = np.random.default_rng(0)
    x    = np.linspace(0, 1, N_GRID, endpoint=False)
    times = []
    with torch.no_grad():
        for _ in range(n_trials):
            u0 = _sample_gaussian_random_field(x, rng)
            u0_tensor = norm.encode(torch.tensor(u0, dtype=torch.float32).unsqueeze(0))
            start = time.perf_counter()
            _ = model(u0_tensor)
            times.append(time.perf_counter() - start)
    return float(np.mean(times[10:]))


def time_per_sample_solver(solver, n_trials):
    rng    = np.random.default_rng(0)
    x      = solver.grid
    t_span = np.linspace(0.0, T_END, N_STEPS)
    times = []
    for _ in range(n_trials):
        u0 = _sample_gaussian_random_field(x, rng)
        start = time.perf_counter()
        solver.solve(u0, t_span)
        times.append(time.perf_counter() - start)
    return float(np.mean(times[10:]))


def main():
    args = parse_args()

    fno    = load_fno(args.fno_checkpoint, args.n_modes)
    mlp    = load_mlp(args.mlp_checkpoint)
    solver = Burgers1DSolver(n_grid=N_GRID, nu=NU)

    dataset_full = BurgersDataset(args.data)
    test_idx = get_test_indices(len(dataset_full), args.seed)
    logger.info(f'Test set size: {len(test_idx)} samples')

    logger.info('\nEvaluating on test set...')
    fno_error = evaluate_on_test_set(fno, args.data, test_idx, use_unit_norm=True)
    mlp_error = evaluate_on_test_set(mlp, args.data, test_idx, use_unit_norm=False)

    logger.info(f'Timing over {args.n_timing_trials} single-sample trials...')
    t_fno    = time_per_sample_fno(fno, args.n_timing_trials)
    t_solver = time_per_sample_solver(solver, args.n_timing_trials)
    speedup  = t_solver / t_fno

    print('\n' + '=' * 52)
    print('TEST SET RESULTS (held-out, never seen during training)')
    print('-' * 52)
    print(f'  FNO relative L2 error:  {fno_error:.4f}')
    print(f'  MLP relative L2 error:  {mlp_error:.4f}')
    print(f'  FNO improvement:        {mlp_error / fno_error:.1f}× lower error')
    print('=' * 52)
    print('\nPER-SAMPLE INFERENCE TIME')
    print('-' * 52)
    print(f'  Classical solver:  {t_solver * 1000:.2f} ms / sample')
    print(f'  FNO:               {t_fno * 1000:.3f} ms / sample')
    print(f'  Speedup:           {speedup:.0f}×')
    print('=' * 52)


if __name__ == '__main__':
    main()
