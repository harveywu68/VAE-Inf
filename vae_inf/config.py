"""Configuration and validation-selected VAE-Inf hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "results"
RANDOM_SEED = 42
NUM_PROJECTIONS = 32
NUM_LATENT_SAMPLES = 100
TCGA_TARGET_CLASS = 16
TCGA_TARGET_DISEASE = "Rectum Adenocarcinoma"


@dataclass(frozen=True)
class HyperParams:
    latent_dim: int
    alpha: float
    beta: float


HYPERPARAMETERS = {
    "creditcard": HyperParams(latent_dim=16, alpha=16.0, beta=2.0),
    "backdoor": HyperParams(latent_dim=20, alpha=25.0, beta=16.0),
    "census": HyperParams(latent_dim=50, alpha=25.0, beta=10.0),
    "tcga": HyperParams(latent_dim=128, alpha=25.0, beta=16.0),
}


@dataclass
class ExperimentConfig:
    dataset: str
    data_root: Path = DEFAULT_DATA_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    batch_size: int = 128
    stage1_epochs: int = 200
    stage2_epochs: int = 100
    stage1_lr: float = 1e-4
    stage2_lr: float = 2e-3
    minority_proportion: float = 1.0
    seed: int = RANDOM_SEED
    num_proj: int = NUM_PROJECTIONS
    num_samples: int = NUM_LATENT_SAMPLES
    covariance_mode: str = "Wasserstein"
    split_ratio: tuple[float, float, float] = (0.6, 0.2, 0.2)
    normalize: bool = True
    stage2_reconstruction_weight: float = 1.0

    @property
    def hyperparams(self) -> HyperParams:
        return HYPERPARAMETERS[canonical_dataset_name(self.dataset)]

    @property
    def result_dir(self) -> Path:
        key = canonical_dataset_name(self.dataset)
        name = "tcga_rectum_adenocarcinoma" if key == "tcga" else key
        if key != "tcga" and self.minority_proportion != 1.0:
            name += f"_p{self.minority_proportion:g}"
        return self.output_root / name


def canonical_dataset_name(name: str) -> str:
    """Normalize the retained dataset aliases."""

    lowered = name.lower()
    if lowered in {"credit", "credit_card", "credit-card", "creditcard"}:
        return "creditcard"
    if "backdoor" in lowered:
        return "backdoor"
    if "census" in lowered:
        return "census"
    if lowered in {"tcga", "tcga_pan_cancer", "tcga-pan-cancer"}:
        return "tcga"
    raise ValueError(f"Unsupported dataset: {name}")


def dataset_defaults(dataset: str) -> tuple[int, float, float, float]:
    """Return batch size, Stage-1 LR, Stage-2 LR, and reconstruction weight."""

    key = canonical_dataset_name(dataset)
    if key == "creditcard":
        return 1280, 1e-4, 2e-3, 1.0
    if key in {"backdoor", "census"}:
        return 128, 1e-4, 2e-3, 1.0
    if key == "tcga":
        return 128, 1e-4, 1e-4, 0.001
    raise ValueError(dataset)


def build_config(args: Any) -> ExperimentConfig:
    batch_size, stage1_lr, stage2_lr, reconstruction_weight = dataset_defaults(args.dataset)
    return ExperimentConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        output_root=args.output_root,
        batch_size=args.batch_size or batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage1_lr=args.stage1_lr or stage1_lr,
        stage2_lr=args.stage2_lr or stage2_lr,
        minority_proportion=args.minority_proportion,
        stage2_reconstruction_weight=reconstruction_weight,
    )

