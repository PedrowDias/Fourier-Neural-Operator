from pathlib import Path

import numpy as np
import pytest

from fno.data.generator import generate_dataset, _sample_gaussian_random_field
from fno.solvers.burgers_1d import Burgers1DSolver


class TestSampleGaussianRandomField:

    def test_output_shape(self):
        x = np.linspace(0, 1, 64, endpoint=False)
        rng = np.random.default_rng(0)
        u = _sample_gaussian_random_field(x, rng)
        assert u.shape == (64,)

    def test_different_seeds_give_different_fields(self):
        x = np.linspace(0, 1, 64, endpoint=False)
        u1 = _sample_gaussian_random_field(x, np.random.default_rng(0))
        u2 = _sample_gaussian_random_field(x, np.random.default_rng(1))
        assert not np.allclose(u1, u2)

    def test_same_seed_is_reproducible(self):
        x = np.linspace(0, 1, 64, endpoint=False)
        u1 = _sample_gaussian_random_field(x, np.random.default_rng(42))
        u2 = _sample_gaussian_random_field(x, np.random.default_rng(42))
        np.testing.assert_array_equal(u1, u2)


class TestGenerateDataset:

    def test_output_file_is_created(self, tmp_path, default_solver):
        out = tmp_path / 'test.npz'
        generate_dataset(default_solver, n_samples=5, t_end=0.5, output_path=out, seed=0)
        assert out.exists()

    def test_output_shapes(self, tmp_path, default_solver):
        out = tmp_path / 'test.npz'
        generate_dataset(default_solver, n_samples=5, t_end=0.5, output_path=out, seed=0)
        data = np.load(out)
        assert data['u0'].shape == (5, 32)
        assert data['u_T'].shape == (5, 32)
        assert data['x'].shape == (32,)

    def test_reproducibility(self, tmp_path, default_solver):
        out1 = tmp_path / 'a.npz'
        out2 = tmp_path / 'b.npz'
        generate_dataset(default_solver, n_samples=5, t_end=0.5, output_path=out1, seed=7)
        generate_dataset(default_solver, n_samples=5, t_end=0.5, output_path=out2, seed=7)
        np.testing.assert_array_equal(np.load(out1)['u0'], np.load(out2)['u0'])

    def test_parent_dirs_created(self, tmp_path, default_solver):
        out = tmp_path / 'nested' / 'dir' / 'test.npz'
        generate_dataset(default_solver, n_samples=3, t_end=0.5, output_path=out, seed=0)
        assert out.exists()
