"""Data loading for the retained VAE-Inf experiments."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import ExperimentConfig, TCGA_TARGET_CLASS, canonical_dataset_name


def _tensor_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def _load_tabular_arrays(data_root: Path, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    tabular_root = data_root / "tabular"
    if dataset == "creditcard":
        path = tabular_root / "creditcard.csv"
        frame = pd.read_csv(path)
        y = frame["Class"].to_numpy().reshape(-1)
        features = frame.drop(columns=["Class"]).copy()
        if "Time" in features.columns:
            features["Time"] = features["Time"].astype(np.float32) / 3600.0
        if "Amount" in features.columns:
            features["Amount"] = np.log1p(features["Amount"].astype(np.float32))
        x = features.to_numpy(dtype=np.float32)
    else:
        path = tabular_root / f"{dataset}.npz"
        with np.load(path, allow_pickle=False) as archive:
            x = archive["X"].astype(np.float32)
            y = archive["y"].reshape(-1)

    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError(f"Invalid arrays in {path}: expected X[n, d] and y[n].")
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) != 2:
        raise ValueError(f"{path} must contain exactly two classes.")
    if set(labels.tolist()) != {0, 1}:
        majority_label = labels[np.argmax(counts)]
        y = (y != majority_label).astype(np.int64)
    else:
        y = y.astype(np.int64)
    return x, y


def _downsample_minority(
    x: np.ndarray,
    y: np.ndarray,
    requested_proportion: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < requested_proportion <= 1:
        raise ValueError("--minority-proportion must be in (0, 1].")
    majority_idx = np.flatnonzero(y == 0)
    minority_idx = np.flatnonzero(y == 1)
    current = len(minority_idx) / len(y)
    if requested_proportion == 1.0 or requested_proportion >= current:
        return x, y

    n_keep = int(requested_proportion * len(majority_idx) / (1.0 - requested_proportion))
    n_keep = max(1, min(n_keep, len(minority_idx)))
    rng = np.random.default_rng(random_state)
    keep = np.concatenate([majority_idx, rng.choice(minority_idx, n_keep, replace=False)])
    rng.shuffle(keep)
    return x[keep], y[keep]


def _build_loaders(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    split_ratio: tuple[float, float, float],
    normalize: bool,
    random_state: int,
    minority_proportion: float = 1.0,
):
    ratios = np.asarray(split_ratio, dtype=float)
    train_ratio, val_ratio, test_ratio = ratios / ratios.sum()
    x_temp, x_test, y_temp, y_test = train_test_split(
        x, y, test_size=test_ratio, random_state=random_state, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp,
        y_temp,
        test_size=val_ratio / (train_ratio + val_ratio),
        random_state=random_state,
        stratify=y_temp,
    )
    x_train, y_train = _downsample_minority(
        x_train, y_train, minority_proportion, random_state
    )

    if normalize:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)
        x_test = scaler.transform(x_test)

    x_train_t = torch.as_tensor(x_train, dtype=torch.float32)
    x_val_t = torch.as_tensor(x_val, dtype=torch.float32)
    x_test_t = torch.as_tensor(x_test, dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train, dtype=torch.long)
    y_val_t = torch.as_tensor(y_val, dtype=torch.long)
    y_test_t = torch.as_tensor(y_test, dtype=torch.long)

    train_loader = _tensor_loader(x_train_t, y_train_t, batch_size, True)
    train_major_loader = _tensor_loader(
        x_train_t[y_train_t == 0],
        torch.zeros(int((y_train_t == 0).sum()), dtype=torch.long),
        batch_size,
        True,
    )
    train_minor_loader = _tensor_loader(
        x_train_t[y_train_t == 1],
        torch.ones(int((y_train_t == 1).sum()), dtype=torch.long),
        batch_size,
        True,
    )
    val_loader = _tensor_loader(x_val_t, y_val_t, batch_size, False)
    test_loader = _tensor_loader(x_test_t, y_test_t, batch_size * 10, False)
    _print_split_info(y_train_t, y_val_t, y_test_t)
    return (
        train_loader,
        train_major_loader,
        train_minor_loader,
        val_loader,
        test_loader,
        x_train_t.shape[1],
    )


def _print_split_info(y_train: torch.Tensor, y_val: torch.Tensor, y_test: torch.Tensor) -> None:
    print("\n[Data] Split summary")
    print(f"  {'split':<8} {'total':>10} {'majority':>12} {'minority':>12}")
    for name, labels in (("train", y_train), ("valid", y_val), ("test", y_test)):
        minority = int((labels == 1).sum())
        print(f"  {name:<8} {len(labels):>10,d} {len(labels) - minority:>12,d} {minority:>12,d}")
    print()


def load_data(config: ExperimentConfig):
    """Load a tabular task or the fixed TCGA Rectum Adenocarcinoma task."""

    key = canonical_dataset_name(config.dataset)
    if key in {"creditcard", "backdoor", "census"}:
        x, y = _load_tabular_arrays(config.data_root, key)
        minority_proportion = config.minority_proportion
    else:
        path = config.data_root / "tcga" / "data.h5"
        with h5py.File(path, mode="r") as database:
            x = database["RNASeq"][...].astype(np.float32)
            labels = database["label"][...]
        y = (labels == TCGA_TARGET_CLASS).astype(np.int64)
        medians = np.nanmedian(x, axis=0)
        rows, columns = np.where(np.isnan(x))
        if rows.size:
            x[rows, columns] = np.take(medians, columns)
        minority_proportion = 1.0

    return _build_loaders(
        x,
        y,
        config.batch_size,
        config.split_ratio,
        config.normalize,
        config.seed,
        minority_proportion,
    )

