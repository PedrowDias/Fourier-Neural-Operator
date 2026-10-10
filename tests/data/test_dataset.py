import numpy as np
import torch
import pytest

from fno.data.dataset import BurgersDataset
from fno.data.generator import generate_dataset
from fno.data.transforms import GaussianNormalizer


@pytest.fixture
def dataset_path(tmp_path, default_solver):
    path = tmp_path / 'burgers.npz'
    generate_dataset(default_solver, n_samples=20, t_end=0.5, output_path=path, seed=0)
    return path


class TestBurgersDataset:

    def test_length(self, dataset_path):
        ds = BurgersDataset(dataset_path)
        assert len(ds) == 20

    def test_item_shapes(self, dataset_path):
        ds = BurgersDataset(dataset_path)
        u0, u_T = ds[0]
        assert u0.shape == (32,)
        assert u_T.shape == (32,)

    def test_items_are_tensors(self, dataset_path):
        ds = BurgersDataset(dataset_path)
        u0, u_T = ds[0]
        assert isinstance(u0, torch.Tensor)
        assert isinstance(u_T, torch.Tensor)

    def test_normalizer_changes_values(self, dataset_path):
        ds_raw = BurgersDataset(dataset_path)
        all_u0 = torch.stack([ds_raw[i][0] for i in range(len(ds_raw))])
        normalizer = GaussianNormalizer(all_u0)
        ds_norm = BurgersDataset(dataset_path, normalizer_u0=normalizer)
        u0_raw, _ = ds_raw[0]
        u0_norm, _ = ds_norm[0]
        assert not torch.allclose(u0_raw, u0_norm)

    def test_normalizer_roundtrip(self, dataset_path):
        ds_raw = BurgersDataset(dataset_path)
        all_u0 = torch.stack([ds_raw[i][0] for i in range(len(ds_raw))])
        normalizer = GaussianNormalizer(all_u0)
        u0_orig, _ = ds_raw[0]
        u0_roundtrip = normalizer.decode(normalizer.encode(u0_orig))
        torch.testing.assert_close(u0_orig, u0_roundtrip)

    def test_build_normalizers_uses_train_only(self, dataset_path):
        train_idx = list(range(16))
        norm_u0, norm_u_T = BurgersDataset.build_normalizers(dataset_path, train_idx)
        assert isinstance(norm_u0, GaussianNormalizer)
        assert isinstance(norm_u_T, GaussianNormalizer)
