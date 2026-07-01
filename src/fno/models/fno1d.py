import torch
import torch.nn as nn
import torch.nn.functional as F

from fno.models.base import Operator


class SpectralConv1d(nn.Module):
    """Spectral convolution layer for 1D inputs.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        n_modes:      Number of Fourier modes to keep. At inference, this is
                      automatically clamped to the number of modes actually
                      available at the current input's resolution
                      (n_grid // 2 + 1), so the same trained weights work at
                      resolutions smaller than what n_modes alone would imply.
    """

    def __init__(self, in_channels: int, out_channels: int, n_modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_modes = n_modes

        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, n_modes, 2)
        )

    def _complex_weights(self) -> torch.Tensor:
        return torch.view_as_complex(self.weights.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply spectral convolution.

        Args:
            x: Shape (batch, in_channels, n_grid). n_grid can be any size.

        Returns:
            Shape (batch, out_channels, n_grid).
        """
        batch, _, n_grid = x.shape

        x_ft = torch.fft.rfft(x, dim=-1)
        available_modes = n_grid // 2 + 1
        # Clamp to whichever is smaller: the modes we have weights for, or
        # the modes that actually exist at this resolution. This is what
        # lets the same trained model run at resolutions smaller than the
        # ones it was configured for.
        modes = min(self.n_modes, available_modes)

        out_ft = torch.zeros(
            batch, self.out_channels, available_modes,
            dtype=torch.cfloat, device=x.device
        )
        weights = self._complex_weights()
        out_ft[:, :, :modes] = torch.einsum(
            "bix,iox->box",
            x_ft[:, :, :modes],
            weights[:, :, :modes],
        )

        return torch.fft.irfft(out_ft, n=n_grid, dim=-1)


class FNOBlock1d(nn.Module):
    """One FNO layer: spectral conv + linear bypass + activation."""

    def __init__(self, channels: int, n_modes: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv1d(channels, channels, n_modes)
        self.bypass = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral_conv(x) + self.bypass(x))


class FNO1d(Operator):
    """Fourier Neural Operator for 1D parametric PDEs.

    Args:
        channels: Width of the hidden representation.
        n_modes:  Number of Fourier modes to keep per layer. Automatically
                  clamped at inference time for inputs smaller than this
                  many modes would require (see SpectralConv1d).
        n_layers: Number of FNO blocks.
    """

    def __init__(
            self,
            channels: int = 64,
            n_modes: int = 16,
            n_layers: int = 4,
    ) -> None:
        super().__init__()

        self.input_projection = nn.Conv1d(2, channels, kernel_size=1)
        self.fno_blocks = nn.Sequential(
            *[FNOBlock1d(channels, n_modes) for _ in range(n_layers)]
        )
        self.output_projection = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_grid = x.shape

        grid = torch.linspace(0, 1, n_grid, device=x.device).reshape(1, 1, n_grid)
        grid = grid.expand(batch, -1, -1)

        x = x.unsqueeze(1)
        x = torch.cat([x, grid], dim=1)

        x = self.input_projection(x)
        x = self.fno_blocks(x)
        x = self.output_projection(x)

        return x.squeeze(1)

