import logging
from pathlib import Path

import numpy as np

from fno.solvers.base import Solver

logger = logging.getLogger(__name__)


def generate_dataset(
    solver: Solver,
    n_samples: int,
    t_end: float,
    output_path: Path,
    seed: int = 42,
    n_time_steps: int = 50,
) -> None:
    '''Generate a dataset of (u0, u_T) pairs and save to disk.

    Initial conditions are sampled from a Gaussian random field — a sum of
    random Fourier modes. This produces smooth but varied functions that give
    the model diverse training examples, following the approach in Li et al.
    (2020).

    The dataset is saved as a single .npz file containing:
        - u0:   Initial conditions, shape (n_samples, n_grid).
        - u_T:  Solutions at t=t_end, shape (n_samples, n_grid).
        - x:    Spatial grid, shape (n_grid,).
        - t_end: Scalar, the end time used.

    Args:
        solver:        Any Solver instance — the grid and dynamics come from it.
        n_samples:     Number of (u0, u_T) pairs to generate.
        t_end:         Time horizon to integrate to.
        output_path:   Where to save the .npz file.
        seed:          Random seed for reproducibility.
        n_time_steps:  Number of interior time steps for the integrator.
                       More steps = more accurate but slower generation.
    '''
    rng = np.random.default_rng(seed)
    x = solver.grid
    n_grid = len(x)

    # Always use at least 3 points so solve_ivp has interior evaluations
    t_span = np.linspace(0.0, t_end, max(n_time_steps, 3))

    u0_all = np.zeros((n_samples, n_grid))
    u_T_all = np.zeros((n_samples, n_grid))

    for i in range(n_samples):
        u0 = _sample_gaussian_random_field(x, rng)
        solution = solver.solve(u0, t_span)
        u0_all[i] = solution[0]
        u_T_all[i] = solution[-1]

        if (i + 1) % max(1, n_samples // 10) == 0:
            logger.info(f'Generated {i + 1}/{n_samples} samples.')

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, u0=u0_all, u_T=u_T_all, x=x, t_end=t_end)
    logger.info(f'Dataset saved to {output_path}.')


def _sample_gaussian_random_field(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    '''Sample a smooth random function via truncated Fourier series.

    Draws random amplitudes and phases for the first few Fourier modes,
    producing a smooth periodic function. Higher modes get smaller amplitudes
    (1/k decay) to ensure smoothness.

    Args:
        x:   Spatial grid, shape (n_grid,).
        rng: NumPy random generator.

    Returns:
        Array of shape (n_grid,).
    '''
    n_modes = 8
    u = np.zeros_like(x)
    for k in range(1, n_modes + 1):
        amplitude = rng.standard_normal() / k
        phase = rng.uniform(0, 2 * np.pi)
        u += amplitude * np.sin(2 * np.pi * k * x + phase)
    return u
