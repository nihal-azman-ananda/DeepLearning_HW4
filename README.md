# DeepLearning_HW4

Comparative implementation of multiple GAN variants on **CIFAR-10** with consistent FID-based evaluation and training diagnostics.

## Project Overview

This repository contains notebook-based experiments for training and evaluating the following generative models:

- **DCGAN**
- **WGAN-GP**
- **ACGAN**
- **ACGAN + Spectral Normalization / Hinge-loss variant**

Each training notebook logs model losses, computes FID over training, and exports artifacts for downstream comparison.

## Repository Structure

- `dcgan.ipynb` — DCGAN training/evaluation workflow.
- `wgan.ipynb` — WGAN-GP training/evaluation workflow.
- `acgan.ipynb` — ACGAN training/evaluation workflow.
- `acgan_sn.ipynb` — ACGAN variant with spectral normalization / hinge-style training.
- `FID.ipynb` — FID utility functions used by training notebooks.
- `compare_performance.ipynb` — Aggregates saved FID arrays and generates final comparison figure.

### Generated Artifacts

Training notebooks save:

- **Loss curves** (`*_LOSS.pdf`)
- **FID curves** (`*_FID.pdf`)
- **Serialized FID histories** (`*_FID.npy`)

Current tracked outputs include:

- `DCGAN_loss.pdf`, `DCGAN_FID.pdf`, `DC_FID.npy`
- `WGAN_Loss.pdf`, `WGAN_FID.pdf`, `WGANGP_FID.npy`
- `ACGAN_LOSS.pdf`, `ACGAN_FID.pdf`, `ACGAN_FID.npy`
- `ACGAN_SNGAN_LOSS.pdf`, `ACGAN_SNGAN_FID.pdf`, `ACGAN_SNGAN_FID.npy`
- `FID_summary.jpg` (summary comparison image)

## Data and Evaluation

- Dataset: **CIFAR-10** (downloaded via `torchvision.datasets.CIFAR10` in notebooks).
- Metric: **Fréchet Inception Distance (FID)** calculated via utilities in `FID.ipynb`.
- Comparison: `compare_performance.ipynb` loads all model FID histories and plots them on one chart.

## Recommended Execution Order

1. Open and run `FID.ipynb` (defines FID helper functions for import).
2. Run one or more model notebooks:
   - `dcgan.ipynb`
   - `wgan.ipynb`
   - `acgan.ipynb`
   - `acgan_sn.ipynb`
3. Run `compare_performance.ipynb` to generate cross-model comparison outputs.

> Note: notebooks use imports such as `from ipynb.fs.full.FID import calculate_fretchet`; ensure the environment supports notebook-to-notebook imports.

## Environment

The notebooks are built around a standard PyTorch stack and common scientific Python tooling:

- Python 3.x
- PyTorch + torchvision
- NumPy
- Matplotlib
- SciPy
- `ipynb` package (for importing from notebooks)

Install dependencies in your environment before running the notebooks.

## Reproducibility Notes

- Since training is stochastic, exact FID trajectories may vary across runs.
- For fair comparison, keep preprocessing, batch sizing, and evaluation cadence consistent across models.
- Prefer running all notebooks on the same hardware/software setup when producing final plots.

## License / Academic Use

This repository appears to be coursework-oriented (`HW4`). If you plan to reuse code, add an explicit license and follow your institution’s academic integrity policy.
