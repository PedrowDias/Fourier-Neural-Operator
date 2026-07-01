# Fourier Neural Operator

An implementation of the **Fourier Neural Operator (FNO)** applied to two
benchmark PDEs:

- **1D Burgers equation** — viscous shock formation, resolution-invariance
  benchmark
- **2D Navier-Stokes equation** — incompressible turbulent flow, pseudo-spectral
  solver

The FNO learns the solution operator of a parametric PDE (mapping initial
conditions to solutions) and generalizes to spatial resolutions that haven't
been seen before, without retraining.

Based on [Li et al. (2020), *Fourier Neural Operator for Parametric Partial
Differential Equations*](https://arxiv.org/abs/2010.08895).

---

## Results

### 1D Burgers equation

**Accuracy (held-out test set)**

| Model                                           | Test relative L2 error | vs MLP  |
|-------------------------------------------------|------------------------|---------|
| MLP baseline                                    | 1.14                   | —       |
| FNO (single resolution, 300 epochs)             | 0.72                   | 1.6×    |
| **FNO (mixed-resolution training, 300 epochs)** | **0.076**              | **15×** |

Mixed-resolution training does more than just enable generalization
across grid sizes, because it also acts as a regularizer. By training on
resolutions
32, 64, and 128 simultaneously, the model can't memorize any single
discretization and is forced to learn the operator itself. A single-resolution
FNO trained on the same data overfits severely (train loss 0.005, test error
0.72). The mixed model gets 0.076, a 9x gap from training strategy alone, same
architecture.

**Resolution invariance**

The FNO is trained simultaneously on resolutions 32, 64, and 128, then evaluated
at resolution 256 without retraining. Per-sample normalisation (unit Gaussian,
computed per sample rather than per dataset) makes this resolution-independent.

| Evaluation resolution | FNO error | MLP error           |
|-----------------------|-----------|---------------------|
| 32                    | 0.56      | N/A (size mismatch) |
| 64                    | 0.19      | 1.12                |
| 128                   | 0.16      | N/A (size mismatch) |
| **256**               | **0.16**  | N/A (size mismatch) |

The FNO maintains consistent accuracy from 64 to 256 points. The MLP cannot run
at any resolution other than its training size

**Per-sample inference speed**

|                 | Classical solver | FNO    | Speedup |
|-----------------|------------------|--------|---------|
| Time per sample | 13.0 ms          | 0.6 ms | **21×** |

**Batch inference speed**

| N samples | Classical solver | FNO    | Speedup |
|-----------|------------------|--------|---------|
| 10        | 109 ms           | 2 ms   | ~55×    |
| 100       | 1274 ms          | 43 ms  | ~30×    |
| 500       | 6325 ms          | 216 ms | ~29×    |

---

### 2D Navier-Stokes equation

**Accuracy**

| Training samples | Val relative L2 error |
|------------------|-----------------------|
| 200              | 0.36                  |
| **1000**         | **0.34**              |

**Inference speed** (64×64 grid)

| N samples | NS solver | FNO2d  | Speedup |
|-----------|-----------|--------|---------|
| 1         | 29 ms     | 4 ms   | 6.5×    |
| 10        | 283 ms    | 33 ms  | 8.6×    |
| 50        | 1349 ms   | 271 ms | ~5×     |

---

## How it works

### The problem

Solving a PDE classically requires numerical integration for every new initial
condition. For 1000 samples this means 1000 independent solver runs, which is
expensive.

### The idea

Train a neural network on a dataset of (initial condition, solution) pairs
produced by the classical solver. After training, the network predicts new
solutions.

### Why FNO and not a standard neural network?

A standard MLP or CNN learns to map one fixed-resolution grid to another. If you
train it on 64-point grids, it only works on 64-point grids. The FNO operates
in **frequency space**:

1. Apply FFT (Fast Fourier Transform) to the input
2. Apply a learned linear transform to the lowest Fourier modes
3. Apply inverse FFT back to physical space

Because the learned weights are in frequency space and don't depend on grid
size, **the same trained model runs at any resolution**. This is the resolution
invariance property.

### Why mixed-resolution training?

Training simultaneously on multiple resolutions (32, 64, 128) does two things:
it enables resolution invariance at inference time, and it acts as a
regularizer. The model must learn
the continuous operator underlying all discretizations. This is why the
mixed-resolution
FNO achieves 0.076 test error while a single-resolution FNO on the same data
achieves 0.72.

---

## Ablation study

| Configuration                          | Test error | Notes                                |
|----------------------------------------|------------|--------------------------------------|
| MLP, 100 epochs                        | 1.14       | No spatial structure, overfits       |
| FNO, single-res, 100 epochs            | 0.29       | Overfits to 64-point grid            |
| FNO, mixed-res, 100 epochs             | 0.116      | Resolution invariant                 |
| FNO, mixed-res, 300 epochs + LR decay  | **0.076**  | Best model                           |
| FNO, mixed-res, 300 epochs, n_modes=32 | 0.087      | More modes hurts: fits noise         |
| FNO, single-res, 300 epochs + LR decay | 0.72       | Severe overfitting without multi-res |

---

## Project structure

```
src/fno/
├── solvers/        # Classical PDE solvers
│   ├── burgers_1d.py          # Finite-difference solver for 1D Burgers
│   └── navier_stokes_2d.py    # Pseudo-spectral solver for 2D NS
├── data/           # Dataset generation, loading, normalisation
├── models/         # Neural architectures
│   ├── mlp.py                 # MLP baseline
│   ├── fno1d.py               # 1D Fourier Neural Operator
│   └── fno2d.py               # 2D Fourier Neural Operator
└── training/       # Trainer, metrics, config

scripts/
├── generate_data.py           # Generate 1D Burgers dataset
├── generate_data_2d.py        # Generate 2D Navier-Stokes dataset
├── train.py                   # Train MLP or FNO1d (single or mixed resolution)
├── train_2d.py                # Train FNO2d
├── evaluate.py                # Held-out test set evaluation
├── benchmark_resolution.py    # Resolution generalization benchmark
├── benchmark_speed.py         # 1D speed benchmark
├── benchmark_2d.py            # 2D accuracy and speed benchmark
└── plot_loss.py               # Plot training curves

tests/                         # Mirrors src/ structure, 61 tests
```

---

## Quickstart

**Install**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**1D Burgers — reproduce best result**

```bash
python scripts/generate_data.py
python scripts/train.py --model fno --mixed-resolution --epochs 300
python scripts/evaluate.py --fno-checkpoint checkpoints/fno_mixed_m16_n1000/checkpoint_epoch_300.pt
python scripts/benchmark_resolution.py
python scripts/benchmark_speed.py
```

**2D Navier-Stokes**

```bash
python scripts/generate_data_2d.py --n-samples 1000 --output data/ns_64_1000.npz
python scripts/train_2d.py --data data/ns_64_1000.npz
python scripts/benchmark_2d.py --data data/ns_64_1000.npz
```

**Run tests**

```bash
python -m pytest
```

---

## Key implementation details

**Spectral convolution** (`src/fno/models/fno1d.py`, `fno2d.py`): The core FNO
operation. Applies FFT, multiplies the lowest `n_modes` Fourier coefficients by
learned complex weights, then applies inverse FFT. Weights are stored as real
tensors and viewed as complex via `torch.view_as_complex`. At inference,
`n_modes` is automatically clamped to the number of modes available at the
current resolution, so the same weights work at any grid size.

**Dynamic spatial grid**: The positional grid is computed from the actual input
size at each forward pass, not stored as a fixed buffer. This is what enables
resolution invariance without any model modification at inference time.

**Unit Gaussian normalisation** (`src/fno/data/transforms.py`): Mixed-resolution
training uses per-sample normalisation (zero mean, unit std per sample) rather
than dataset-level statistics. This is resolution-independent and consistent
between training and evaluation.

**Pseudo-spectral NS solver** (`src/fno/solvers/navier_stokes_2d.py`): Computes
spatial derivatives exactly in frequency space. Velocity is recovered from
vorticity via the Poisson equation (trivial in Fourier space). Uses adaptive RK4
timesteps with a CFL-based stability condition and 2/3 dealiasing.

**Resolution batch sampler** (`scripts/train.py`): Ensures each batch contains
samples from one resolution only, since tensors in a batch must share the same
shape. Batch order is shuffled across resolutions each epoch.

**Learning rate schedule**: Step decay (halved every 30 epochs), following Li et
al. (2020). Eliminates training instability and allows the optimizer to
fine-tune after initial convergence.

---
