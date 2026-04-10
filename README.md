# SpectralNet v2

**SpectralNet v2: Operator Learning via Resolvent-Inspired Spectral Architecture with Chernoff Approximations**

*Sergey V. Shpital*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19497807.svg)](https://doi.org/10.5281/zenodo.19497807)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Overview

This repository contains the code accompanying the paper on **SpectralNet v2** — an extension of the [SpectralNet](https://github.com/shpital/spectralnet) architecture to **operator learning for PDEs**.

The core idea: a learnable spectral layer acts as a discrete approximation of a small-step evolution family, whose repeated composition approximates a semigroup. Dense aggregation of intermediate states with exponentially decaying weights approximates the resolvent as a Laplace transform of the evolution.

SpectralNet v2 applies this construction to learn solution operators of the form

$$\mathcal{G}: u_0 \mapsto u(T)$$

on two benchmark PDE problems:
- **Burgers equation** (1D, viscosity ν = 0.01)
- **Darcy flow** (2D, 64×64 grid)

## Installation

```bash
git clone https://github.com/shpital/spectralnet-v2.git
cd spectralnet-v2
pip install -r requirements.txt
```

## Project Structure

```
├── conf/                   # Hydra configuration files
│   ├── config.yaml         #   root config
│   ├── model/main.yaml     #   model hyperparameters
│   ├── training/default.yaml
│   └── dataset/
│       ├── burgers1d.yaml
│       └── darcy2d.yaml
├── src/                    # Python source code
│   ├── models.py           #   SpectralNet1D (core architecture)
│   ├── models_2d.py        #   SpectralNet2D
│   ├── fno.py              #   FNO baseline (1D & 2D)
│   ├── data_gen.py         #   Burgers 1D data generator
│   ├── darcy_data_gen.py   #   Darcy 2D data generator
│   ├── train_hydra.py      #   Training loop (1D, Hydra)
│   ├── train_hydra_2d.py   #   Training loop (2D, Hydra)
│   ├── train_fno.py        #   FNO training (1D)
│   ├── train_fno_2d.py     #   FNO training (2D)
│   ├── collect_*.py        #   Result aggregation scripts
│   └── plot_*.py           #   Plotting utilities
├── scripts/                # Shell scripts to reproduce experiments
│   ├── run_phase0_*.sh     #   Phase 0: data sanity checks
│   ├── run_phase1_*.sh     #   Phase 1: operator sanity
│   ├── run_phase2_*.sh     #   Phase 2: tiny overfit test
│   ├── run_phase3_*.sh     #   Phase 3: pilot training
│   ├── run_phase4_*.sh     #   Phase 4: baseline comparison
│   ├── run_phase5_*.sh     #   Phase 5: sensitivity analysis
│   ├── run_phase_B*.sh     #   Stage B: 1D ablations & multi-seed
│   ├── run_phase_C*.sh     #   Stage C: 2D Darcy experiments
│   ├── run_phase_D*.sh     #   Stage D: efficiency & multi-seed
│   └── run_phase_E*.sh     #   Stage E: FNO grid search
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

### 1. Generate Data

**Burgers 1D:**
```bash
python src/data_gen.py
```

**Darcy 2D:**
```bash
mkdir -p data
python src/darcy_data_gen.py \
    --num_samples 1200 --resolution 64 \
    --output_path data/darcy_2d_full.npz
```

### 2. Train SpectralNet

**Burgers 1D (default config):**
```bash
python src/train_hydra.py \
    name="spectralnet_1d" \
    model.order=S_circ_F \
    model.hidden_channels=64 \
    model.num_steps=8 \
    model.num_blocks=2 \
    training.epochs=200
```

**Darcy 2D:**
```bash
python src/train_hydra_2d.py \
    name="spectralnet_2d" \
    dataset=darcy2d \
    model.hidden_channels=32 \
    model.modes=12 \
    training.epochs=500
```

### 3. Train FNO Baseline

```bash
python src/train_fno.py \
    name="fno_1d_baseline" \
    model.hidden_channels=64 \
    model.modes=16 \
    training.epochs=200
```

### 4. Reproduce All Experiments

The `scripts/` directory contains shell scripts for every experimental phase reported in the paper. Run them sequentially:

```bash
# Stage A: 1D Burgers experiments
bash scripts/run_phase0_data_sanity.sh
bash scripts/run_phase1_operator_sanity.sh
bash scripts/run_phase2_tiny_overfit.sh
bash scripts/run_phase3_pilot.sh
bash scripts/run_phase4_baseline.sh
bash scripts/run_phase5_sensitivity.sh

# Stage B: 1D ablations & multi-seed
bash scripts/run_phase_B0_multiseed.sh
bash scripts/run_phase_B1_lowrank.sh
bash scripts/run_phase_B2_spatial.sh
# ... etc.

# Stage C: 2D Darcy experiments
bash scripts/run_phase_C0_data_gen.sh
bash scripts/run_phase_C1_5_tiny_overfit.sh
bash scripts/run_phase_C2_baseline.sh
# ... etc.
```

> **Note:** Scripts use `mamba run -n spectralnet_310` to activate the conda environment. Adjust the environment name if needed, or remove the wrapper to use the current environment.

## Architecture

The **LinearEvolutionBlock** — the core building block — computes:

$$R_N(x) = \sum_{t=0}^{N-1} \alpha_t \, E^t(x), \quad \alpha_t \propto e^{-\lambda t}$$

where $E = S \circ F$ is a composition of:
- **SpectralOperator** $F$: diagonal + low-rank multiplication in Fourier space ($D + UV^*$)
- **SpatialOperator** $S$: local convolution with circular padding

The full model stacks Lift → [LinearEvolutionBlock × L] → Projection.

Four spatial operator variants are available: `simple`, `structured_stencil`, `drift_diffusion`, `remizov`.

## License

This project is licensed under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite:

```bibtex
@misc{shpital2026spectralnetv2,
      title={SpectralNet v2: Operator Learning via Resolvent-Inspired Spectral Architecture},
      author={Sergey V. Shpital},
      year={2026},
      doi={10.5281/zenodo.19497807},
      url={https://doi.org/10.5281/zenodo.19497807},
      publisher={Zenodo}
}
```

## See Also

- [SpectralNet v1](https://github.com/shpital/spectralnet) — the original vision/classification version
