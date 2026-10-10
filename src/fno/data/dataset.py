from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset

from fno.data.transforms import GaussianNormalizer, UnitGaussianNormalizer


class BurgersDataset(Dataset):
    '''PyTorch Dataset for Burgers equation (u0, u_T) pairs at a fixed resolution.

    Supports two normalisation modes:
    - GaussianNormalizer: fitted on training data, used for single-resolution training.
    - UnitGaussianNormalizer: per-sample, used for mixed-resolution training.

    Args:
        path:            Path to the .npz file.
        normalizer_u0:   Optional normalizer for inputs.
        normalizer_u_T:  Optional normalizer for targets.
    '''

    def __init__(
        self,
        path: Path,
        normalizer_u0:  GaussianNormalizer | UnitGaussianNormalizer | None = None,
        normalizer_u_T: GaussianNormalizer | UnitGaussianNormalizer | None = None,
    ) -> None:
        data = np.load(path)
        self.u0  = torch.tensor(data['u0'],  dtype=torch.float32)
        self.u_T = torch.tensor(data['u_T'], dtype=torch.float32)
        self.x   = torch.tensor(data['x'],   dtype=torch.float32)

        self.normalizer_u0  = normalizer_u0
        self.normalizer_u_T = normalizer_u_T

    def __len__(self) -> int:
        return len(self.u0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        u0  = self.u0[idx]
        u_T = self.u_T[idx]

        if isinstance(self.normalizer_u0, UnitGaussianNormalizer):
            u0 = self.normalizer_u0.encode(u0)
        elif self.normalizer_u0 is not None:
            u0 = self.normalizer_u0.encode(u0)

        if isinstance(self.normalizer_u_T, UnitGaussianNormalizer):
            u_T = self.normalizer_u_T.encode(u_T)
        elif self.normalizer_u_T is not None:
            u_T = self.normalizer_u_T.encode(u_T)

        return u0, u_T

    @staticmethod
    def build_normalizers(
        path: Path,
        train_indices: list[int],
    ) -> tuple[GaussianNormalizer, GaussianNormalizer]:
        '''Build GaussianNormalizers from the training split only.'''
        data = np.load(path)
        u0_train  = torch.tensor(data['u0'][train_indices],  dtype=torch.float32)
        u_T_train = torch.tensor(data['u_T'][train_indices], dtype=torch.float32)
        return GaussianNormalizer(u0_train), GaussianNormalizer(u_T_train)

    @staticmethod
    def build_unit_normalizers() -> tuple[UnitGaussianNormalizer, UnitGaussianNormalizer]:
        '''Build per-sample normalizers for mixed-resolution training.'''
        return UnitGaussianNormalizer(), UnitGaussianNormalizer()


def build_mixed_resolution_dataset(paths: list[Path]) -> ConcatDataset:
    '''Build a dataset combining samples from multiple resolutions.

    Uses UnitGaussianNormalizer so normalisation is resolution-independent —
    no fitted statistics needed, no cross-resolution leakage.

    Args:
        paths: List of .npz file paths, one per resolution.

    Returns:
        ConcatDataset of all BurgersDatasets.
    '''
    norm_u0, norm_u_T = BurgersDataset.build_unit_normalizers()
    datasets = [BurgersDataset(path, norm_u0, norm_u_T) for path in paths]
    return ConcatDataset(datasets)
