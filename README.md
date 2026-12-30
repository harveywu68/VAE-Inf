# VAE-Inf

[![Paper](https://img.shields.io/badge/Paper-b44738?style=flat-square)](https://openreview.net/pdf?id=XSgjCi4iCf) [![Project Website](https://img.shields.io/badge/Project%20Website-225b91?style=flat-square)](https://harveywu68.github.io/VAE-Inf/)

Official implementation of [**VAE-Inf: A Statistically Interpretable Generative Paradigm for Imbalanced Classification**](https://openreview.net/forum?id=XSgjCi4iCf), accepted by **Transactions on Machine Learning Research (TMLR)** in August 2026.

## Introduction

Imbalanced classification remains a pervasive challenge in machine learning, particularly when minority samples are too scarce to provide a robust discriminative boundary. In such extreme scenarios, conventional models often suffer from unstable decision boundaries and a lack of reliable error control. To bridge the gap between generative modeling and discriminative classification, we propose a two-stage framework **VAE-Inf** that integrates deep representation learning with statistically interpretable projection scoring and distribution-free calibration.

In the first stage, we adopt a one-class modeling perspective by training a variational autoencoder (VAE) exclusively on majority-class data to capture the underlying reference distribution. The resulting latent posteriors are aggregated via a Wasserstein barycenter to construct a global Gaussian reference model, providing a geometrically principled baseline for the majority class. In the second stage, we transform this generative foundation into a discriminative classifier by fine-tuning the encoder with limited minority samples. This is achieved through a novel distribution-aware loss that enforces probabilistic separation between classes based on variance-normalized projection statistics.

## Overview

VAE-Inf follows three main steps:

1. **Majority-distribution modeling:** train a VAE using majority-class samples and aggregate the latent posteriors into a global Gaussian reference distribution through a Wasserstein barycenter.
2. **Distribution-aware fine-tuning:** fine-tune the encoder using the available minority samples and a variance-normalized projection loss that encourages separation from the majority reference.
3. **Statistical inference:** compute latent projection scores for classification and optionally calibrate thresholds to control Type-I or Type-II error.

![Overview of the VAE-Inf framework](VAE-inf_framework.jpg)

## Repository Structure

```text
VAE-Inf-camera-ready/
├── README.md
├── LICENSE
├── requirements.txt
├── VAE-inf_framework.jpg
├── data/
│   ├── README.md                 # Dataset formats and expected paths
│   └── tabular/
│       └── backdoor.npz          # Demonstration dataset
└── vae_inf/
    ├── __init__.py
    ├── config.py                 # Hyperparameters and experiment configuration
    ├── data.py                   # Data loading, splitting, and preprocessing
    ├── models.py                 # Tabular and TCGA VAE architectures
    ├── training.py               # Stage-1 and Stage-2 training procedures
    ├── inference.py              # Projection scoring, metrics, and calibration
    └── run_experiment.py         # Command-line experiment entry point
```

Running an experiment creates checkpoints, logs, latent statistics, and `summary.json` under the configured output directory.

## Environment Setup

The experiments were prepared with Python 3.11 and PyTorch 2.6.0. We recommend using a dedicated virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU execution, install the PyTorch build matching your CUDA environment if the pinned build in `requirements.txt` is not suitable.

## Data

The repository includes the Backdoor dataset for demonstration:

```text
data/tabular/backdoor.npz
```

The file contains arrays `X` (features) and `y` (binary labels). Class `0` is treated as the majority class and class `1` as the minority class.

The same entry point supports the other tabular datasets used in the paper. Place the corresponding file under `data/tabular/` and change the `--dataset` value:

- `data/tabular/census.npz`: arrays `X` and `y`.
- `data/tabular/creditcard.csv`: feature columns and a binary `Class` column.

Further schema details are provided in [`data/README.md`](data/README.md).

For TCGA, this repository provides one-vs-rest classification for target class `16`, Rectum Adenocarcinoma. TCGA data are not redistributed; place the HDF5 file at `data/tcga/data.h5` with datasets named `RNASeq` and `label`.

## Running Experiments

Run commands from the repository root.

### Backdoor

```bash
python -m vae_inf.run_experiment --dataset backdoor
```

For the limited-minority setting:

```bash
python -m vae_inf.run_experiment \
  --dataset backdoor \
  --minority-proportion 0.002
```

To calibrate the decision rule for a target Type-I error, Type-II error, or both:

```bash
python -m vae_inf.run_experiment --dataset backdoor --target-type-i-error 0.01
python -m vae_inf.run_experiment --dataset backdoor --target-type-ii-error 0.10
python -m vae_inf.run_experiment --dataset backdoor --target-type-i-error 0.01 --target-type-ii-error 0.10
```

### Other Tabular Datasets

After adding the corresponding data file:

```bash
python -m vae_inf.run_experiment --dataset census
python -m vae_inf.run_experiment --dataset creditcard
```

### TCGA

After adding `data/tcga/data.h5`:

```bash
python -m vae_inf.run_experiment --dataset tcga
```

This command uses the fixed target class `16` for Rectum Adenocarcinoma.

## Command-line Options

| Option | Description | Default |
| --- | --- | --- |
| `--dataset NAME` | Dataset to run: `backdoor`, `census`, `creditcard`, or `tcga`. | Required |
| `--data-root PATH` | Root directory containing the `tabular/` or `tcga/` data directory. | `<repository>/data` |
| `--output-root PATH` | Root directory for generated checkpoints, logs, and summaries. | `<repository>/results` |
| `--minority-proportion P` | Requested class-1 proportion in the tabular training split. Use `1.0` to retain all available minority samples. | `1.0` |
| `--batch-size N` | Mini-batch size. When omitted, a dataset-specific value is used. | Dataset-specific |
| `--stage1-epochs N` | Number of epochs for majority-only VAE pretraining. | `200` |
| `--stage2-epochs N` | Maximum number of epochs for VAE-Inf encoder fine-tuning. | `100` |
| `--stage1-lr LR` | Learning rate for Stage 1. When omitted, a dataset-specific value is used. | Dataset-specific |
| `--stage2-lr LR` | Learning rate for Stage 2. When omitted, a dataset-specific value is used. | Dataset-specific |
| `--target-type-i-error P` | Calibrate a threshold on validation majority scores for the requested Type-I error level. | Disabled |
| `--target-type-ii-error P` | Calibrate a threshold on validation minority scores for the requested Type-II error level. | Disabled |
| `--force-stage1` | Retrain Stage 1 even when `stage1_vae.pt` already exists. | Disabled |
| `--eval-only` | Skip training and evaluate existing Stage-1 and Stage-2 checkpoints. | Disabled |
| `--stage2-checkpoint PATH` | Stage-2 checkpoint to load with `--eval-only`; otherwise `stage2_best.pt` is used. | Dataset output directory |
| `--log` | Save terminal output to `run.log` in the experiment output directory. | Disabled |
| `--cpu` | Force CPU execution even when CUDA is available. | Disabled |

The implementation uses a fixed seed of `42` for reproducible data splitting, model training, latent sampling, and projection generation.

## Acknowledgements

We thank for the code repository: [**DeepOD**](https://github.com/xuhongzuo/DeepOD) and [**ADBench**](https://github.com/Minqi824/ADBench).

## Citation

```bibtex
@article{wu2026vaeinf,
  title={{VAE}-Inf: A Statistically Interpretable Generative Paradigm for Imbalanced Classification},
  author={Hongfei Wu and Ruijian Han and Yancheng Yuan},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=XSgjCi4iCf},
  note={}
}
```

## License

This project is released under the [MIT License](LICENSE).
