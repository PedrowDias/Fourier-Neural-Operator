"""Export the trained FNO1d model to ONNX for in-browser inference.

The trained model uses torch.fft.rfft/irfft internally, which have
inconsistent support in ONNX Runtime's browser (WASM/WebGL) backends.
To guarantee correctness and universal browser compatibility, this script
replaces the FFT operations with an exactly equivalent matrix multiplication:

  1. Numerically construct the DFT matrix by feeding unit impulses through
     torch.fft.rfft, and the IDFT matrix the same way through torch.fft.irfft.
     This captures the *exact* linear operator PyTorch uses, including its
     specific normalisation convention — not a hand-derived formula that
     could have a sign or scaling bug.
  2. Build an ONNX-exportable version of SpectralConv1d that uses only
     matmul instead of fft/ifft.
  3. Load the trained weights into this version (the learned parameters
     are unchanged; only the FFT computation path is replaced).
  4. Export one ONNX file per resolution (32, 64, 128, 256), since each
     resolution needs its own fixed-size DFT/IDFT matrix.

Usage:
    python export_onnx.py --checkpoint checkpoints/fno_mixed/checkpoint_epoch_300.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESOLUTIONS = [32, 64, 128, 256, 512, 1024]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('checkpoints/fno_mixed/checkpoint_epoch_300.pt'))
    parser.add_argument('--n-modes', type=int, default=16)
    parser.add_argument('--channels', type=int, default=64)
    parser.add_argument('--output-dir', type=Path, default=Path('onnx_export'))
    return parser.parse_args()


def build_dft_matrices(n_grid: int, n_modes: int) -> tuple[torch.Tensor, torch.Tensor]:
    '''Numerically construct the exact linear operators for rfft and irfft,
    restricted to the lowest n_modes frequencies.

    Returns:
        dft_matrix:  Shape (2, n_modes, n_grid). dft_matrix[0] is the real
                     part, dft_matrix[1] the imaginary part, of the operator
                     x -> rfft(x)[:n_modes].
        idft_matrix: Shape (n_grid, 2, n_modes). The operator mapping
                     (real, imag) frequency-domain coefficients (zero-padded
                     to n_grid//2+1) back to a real physical-space signal.
    '''
    available_modes = n_grid // 2 + 1
    modes = min(n_modes, available_modes)

    # --- Forward: probe rfft with unit impulses ---
    eye = torch.eye(n_grid)
    fft_out = torch.fft.rfft(eye, dim=-1)          # (n_grid, available_modes) complex
    fft_out = fft_out[:, :modes]                    # keep only first `modes`
    dft_real = fft_out.real.T                       # (modes, n_grid)
    dft_imag = fft_out.imag.T                       # (modes, n_grid)

    # --- Inverse: probe irfft with unit impulses in each mode ---
    idft_real_cols = []
    idft_imag_cols = []
    for k in range(modes):
        impulse_real = torch.zeros(available_modes, dtype=torch.cfloat)
        impulse_real[k] = 1.0 + 0.0j
        idft_real_cols.append(torch.fft.irfft(impulse_real, n=n_grid))

        impulse_imag = torch.zeros(available_modes, dtype=torch.cfloat)
        impulse_imag[k] = 0.0 + 1.0j
        idft_imag_cols.append(torch.fft.irfft(impulse_imag, n=n_grid))

    idft_real = torch.stack(idft_real_cols, dim=1)  # (n_grid, modes)
    idft_imag = torch.stack(idft_imag_cols, dim=1)  # (n_grid, modes)

    return (dft_real, dft_imag), (idft_real, idft_imag)


class MatmulSpectralConv1d(nn.Module):
    '''ONNX-exportable replacement for SpectralConv1d.

    Computes the identical operation as the trained SpectralConv1d, but
    using precomputed DFT/IDFT matrices and matmul instead of torch.fft.
    '''

    def __init__(self, in_channels, out_channels, n_modes, n_grid):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        (dft_real, dft_imag), (idft_real, idft_imag) = build_dft_matrices(n_grid, n_modes)
        self.modes = dft_real.shape[0]

        self.register_buffer('dft_real', dft_real)    # (modes, n_grid)
        self.register_buffer('dft_imag', dft_imag)     # (modes, n_grid)
        self.register_buffer('idft_real', idft_real)   # (n_grid, modes)
        self.register_buffer('idft_imag', idft_imag)   # (n_grid, modes)

        # Same parameter shape as the trained model: (in, out, n_modes, 2)
        self.weights = nn.Parameter(torch.zeros(in_channels, out_channels, n_modes, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_channels, n_grid)
        # Forward transform via matmul: (batch, in_ch, modes)
        x_ft_real = torch.einsum('mn,bin->bim', self.dft_real, x)
        x_ft_imag = torch.einsum('mn,bin->bim', self.dft_imag, x)

        w_real = self.weights[:, :, :self.modes, 0]  # (in, out, modes)
        w_imag = self.weights[:, :, :self.modes, 1]

        # Complex multiply: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        out_real = torch.einsum('bim,iom->bom', x_ft_real, w_real) - \
                   torch.einsum('bim,iom->bom', x_ft_imag, w_imag)
        out_imag = torch.einsum('bim,iom->bom', x_ft_real, w_imag) + \
                   torch.einsum('bim,iom->bom', x_ft_imag, w_real)

        # Inverse transform via matmul: (batch, out_ch, n_grid)
        out = torch.einsum('nm,bom->bon', self.idft_real, out_real) + \
              torch.einsum('nm,bom->bon', self.idft_imag, out_imag)
        return out


class MatmulFNOBlock1d(nn.Module):
    def __init__(self, channels, n_modes, n_grid):
        super().__init__()
        self.spectral_conv = MatmulSpectralConv1d(channels, channels, n_modes, n_grid)
        self.bypass = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        return F.gelu(self.spectral_conv(x) + self.bypass(x))


class ONNXExportableFNO1d(nn.Module):
    '''Fixed-resolution, ONNX-exportable version of FNO1d.

    Mathematically identical to the trained FNO1d at the given n_grid, but
    with all FFT operations replaced by equivalent matrix multiplications.
    '''

    def __init__(self, n_grid, channels=64, n_modes=16, n_layers=4):
        super().__init__()
        self.n_grid = n_grid

        x_coord = torch.linspace(0, 1, n_grid).reshape(1, 1, n_grid)
        self.register_buffer('grid', x_coord)

        self.input_projection = nn.Conv1d(2, channels, kernel_size=1)
        self.fno_blocks = nn.ModuleList(
            [MatmulFNOBlock1d(channels, n_modes, n_grid) for _ in range(n_layers)]
        )
        self.output_projection = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def forward(self, x):
        batch = x.shape[0]
        grid = self.grid.expand(batch, -1, -1)
        x = x.unsqueeze(1)
        x = torch.cat([x, grid], dim=1)
        x = self.input_projection(x)
        for block in self.fno_blocks:
            x = block(x)
        x = self.output_projection(x)
        return x.squeeze(1)


def load_weights_into_exportable(exportable: ONNXExportableFNO1d, state_dict: dict) -> None:
    '''Copy weights from the trained FNO1d state_dict into the ONNX-exportable
    architecture.

    Both architectures use identical key paths for every trained parameter
    (input_projection, fno_blocks.{i}.spectral_conv.weights,
    fno_blocks.{i}.bypass, output_projection) since both use an indexable
    container of FNOBlock1d modules. strict=False allows this because the
    exportable model has extra buffers (dft_real, dft_imag, idft_real,
    idft_imag, grid) that are freshly computed constants, not trained values,
    and are absent from the trained model's state_dict.
    '''
    missing, unexpected = exportable.load_state_dict(state_dict, strict=False)
    trained_buffers = {'dft_real', 'dft_imag', 'idft_real', 'idft_imag', 'grid'}
    unexpected_missing = [k for k in missing if not any(b in k for b in trained_buffers)]
    if unexpected_missing:
        raise RuntimeError(f'Unexpected missing keys when loading weights: {unexpected_missing}')
    if unexpected:
        raise RuntimeError(f'Unexpected extra keys in trained state_dict: {unexpected}')


def verify_equivalence(trained_model, exportable_model, n_grid: int) -> float:
    '''Sanity check: run both models on the same random input and report
    the maximum absolute difference. Should be extremely small (~1e-5),
    confirming the matmul version is numerically equivalent to the FFT version.
    '''
    x = torch.randn(2, n_grid)
    with torch.no_grad():
        out_trained = trained_model(x)
        out_exportable = exportable_model(x)
    return (out_trained - out_exportable).abs().max().item()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from fno.models.fno1d import FNO1d

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    trained_model = FNO1d(channels=args.channels, n_modes=args.n_modes)
    trained_model.load_state_dict(checkpoint['model_state_dict'])
    trained_model.eval()

    for n_grid in RESOLUTIONS:
        print(f'\nExporting resolution {n_grid}...')

        exportable = ONNXExportableFNO1d(
            n_grid=n_grid, channels=args.channels, n_modes=args.n_modes
        )
        load_weights_into_exportable(exportable, trained_model.state_dict())
        exportable.eval()

        max_diff = verify_equivalence(trained_model, exportable, n_grid)
        print(f'  Max difference vs trained model: {max_diff:.2e}')
        if max_diff > 1e-3:
            print('  WARNING: difference is larger than expected — check weight loading.')

        dummy_input = torch.randn(1, n_grid)
        onnx_path = args.output_dir / f'fno_{n_grid}.onnx'

        torch.onnx.export(
            exportable,
            dummy_input,
            str(onnx_path),
            input_names=['initial_condition'],
            output_names=['solution'],
            opset_version=17,
            dynamic_axes={'initial_condition': {0: 'batch'}, 'solution': {0: 'batch'}},
        )

        # The exporter may have split the model into a small .onnx graph file
        # plus a separate .onnx.data weights file ("external data"). Loading
        # that split format in the browser is fragile and version-sensitive.
        # Since this model is small, consolidate everything into one
        # self-contained file instead.
        import onnx
        onnx_model = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save(onnx_model, str(onnx_path))
        external_data_path = Path(str(onnx_path) + '.data')
        if external_data_path.exists():
            external_data_path.unlink()

        size_kb = onnx_path.stat().st_size / 1024
        print(f'  Saved to {onnx_path} ({size_kb:.0f} KB)')

    print('\nDone. Copy the onnx_export/ folder into your portfolio site at public/models/.')


if __name__ == '__main__':
    main()
