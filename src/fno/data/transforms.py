import numpy as np
import torch


class GaussianNormalizer:
    '''Normalises a tensor to zero mean and unit variance.

    Computed from training data only, then applied consistently to train,
    validation, and test splits. Prevents data leakage.

    Args:
        data: Training data tensor, shape (n_samples, n_grid).
        eps:  Small constant added to std to avoid division by zero.
    '''

    def __init__(self, data: torch.Tensor, eps: float = 1e-8) -> None:
        self.mean = data.mean(dim=0)
        self.std  = data.std(dim=0) + eps

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


class UnitGaussianNormalizer:
    '''Normalises each sample individually by its own mean and std.

    Unlike GaussianNormalizer, this requires no fitted statistics and works
    across any resolution — making it the correct choice for mixed-resolution
    training where samples from different grids are combined.

    This is the normalisation strategy used in Li et al. (2020).

    Args:
        eps: Small constant added to std to avoid division by zero.
    '''

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        '''Normalise each sample by its own mean and std.

        Args:
            x: Shape (n_grid,) for a single sample or (batch, n_grid) for a batch.
        '''
        if x.dim() == 1:
            return (x - x.mean()) / (x.std() + self.eps)
        return (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + self.eps)

    def decode(self, x: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        '''Reverse normalisation using the original sample's statistics.

        Args:
            x:        Normalised tensor, same shape as original.
            original: The original unnormalised input, used to recover mean/std.
        '''
        if original.dim() == 1:
            return x * (original.std() + self.eps) + original.mean()
        mean = original.mean(dim=-1, keepdim=True)
        std  = original.std(dim=-1, keepdim=True) + self.eps
        return x * std + mean
