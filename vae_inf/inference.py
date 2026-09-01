"""Projection scoring, evaluation, and distribution-free calibration."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def sample_projection_vectors(
    latent_dim: int,
    num_proj: int,
    device: torch.device,
    seed: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if seed is not None and generator is not None:
        raise ValueError("Pass either seed or generator, not both.")
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
    vectors = torch.randn(num_proj, latent_dim, device=device, generator=generator)
    return F.normalize(vectors, dim=1)


def compute_projection_distances(
    z: torch.Tensor,
    projections: torch.Tensor,
    mu_overall: torch.Tensor,
    sigma_overall: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    distances = ((z @ projections.t()) - (mu_overall @ projections.t())).pow(2)
    if sigma_overall.ndim == 1:
        variances = projections.pow(2) @ sigma_overall
    else:
        variances = torch.einsum("ki,ij,kj->k", projections, sigma_overall, projections)
    return distances.clamp(max=1e6), variances.clamp(min=1e-6)


@torch.no_grad()
def infer_latent_score(
    model,
    data_loader,
    mu_overall: torch.Tensor,
    sigma_overall: torch.Tensor,
    alpha: float,
    num_proj: int,
    num_samples: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the VAE-Inf projection score for every sample."""

    model.eval()
    projections = sample_projection_vectors(
        mu_overall.size(0), num_proj, device, seed=seed
    )
    latent_generator = torch.Generator(device=device)
    latent_generator.manual_seed(seed + 1)
    y_true: list[int] = []
    y_score: list[float] = []

    for x, labels in data_loader:
        x = x.to(device)
        mu, logvar = model.encode(x)
        std = torch.exp(0.5 * logvar)
        noise = torch.randn(
            num_samples,
            *std.shape,
            device=device,
            generator=latent_generator,
        )
        z = mu.unsqueeze(0) + noise * std.unsqueeze(0)
        samples, batch, latent_dim = z.shape
        distances, variances = compute_projection_distances(
            z.reshape(samples * batch, latent_dim),
            projections,
            mu_overall,
            sigma_overall,
        )
        ratios = distances.reshape(samples, batch, num_proj) / variances.view(1, 1, -1)
        scores = ratios.mean(dim=0).mean(dim=1)
        y_true.extend(labels.tolist())
        y_score.extend(scores.cpu().tolist())

    labels_t = torch.tensor(y_true)
    scores_t = torch.tensor(y_score)
    return labels_t, scores_t, (scores_t > alpha).long()


def evaluate_scores(
    y_true: torch.Tensor,
    y_score: torch.Tensor,
    y_pred: torch.Tensor,
) -> dict[str, float]:
    truth = y_true.numpy().astype(int)
    scores = y_score.numpy()
    predictions = y_pred.numpy().astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    majority_percent = 100.0 * np.sum(truth == 0) / len(truth)
    empirical_threshold = np.percentile(scores, majority_percent)
    empirical_predictions = (scores >= empirical_threshold).astype(int)
    _, _, f1_at_rate, _ = precision_recall_fscore_support(
        truth, empirical_predictions, average="binary", zero_division=0
    )
    return {
        "auc": float(roc_auc_score(truth, scores)),
        "auprc": float(average_precision_score(truth, scores)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1_score": float(f1_score(truth, predictions, zero_division=0)),
        "f1_at_true_minority_rate": float(f1_at_rate),
        "mcc": float(matthews_corrcoef(truth, predictions)),
        "type_i_error": float(fp / (tn + fp)) if tn + fp else 0.0,
        "type_ii_error": float(fn / (tp + fn)) if tp + fn else 0.0,
    }


def finite_sample_quantile(scores: np.ndarray, q: float) -> float:
    if len(scores) == 0:
        raise ValueError("Cannot calibrate a threshold from an empty score set.")
    rank = max(1, min(len(scores), math.ceil(q * (len(scores) + 1))))
    return float(np.partition(scores, rank - 1)[rank - 1])


def calibrate_thresholds(
    y_valid: torch.Tensor,
    score_valid: torch.Tensor,
    target_type_i: float | None,
    target_type_ii: float | None,
) -> dict[str, dict[str, float]]:
    truth = y_valid.numpy().astype(int)
    scores = score_valid.numpy()
    thresholds: dict[str, dict[str, float]] = {}
    if target_type_i is not None:
        if not 0 < target_type_i < 1:
            raise ValueError("--target-type-i-error must be in (0, 1).")
        thresholds["type_i_control"] = {
            "target_error": target_type_i,
            "threshold": finite_sample_quantile(scores[truth == 0], 1.0 - target_type_i),
        }
    if target_type_ii is not None:
        if not 0 < target_type_ii < 1:
            raise ValueError("--target-type-ii-error must be in (0, 1).")
        thresholds["type_ii_control"] = {
            "target_error": target_type_ii,
            "threshold": finite_sample_quantile(scores[truth == 1], target_type_ii),
        }
    return thresholds


def evaluate_calibration(
    valid_outputs: tuple[torch.Tensor, torch.Tensor],
    test_outputs: tuple[torch.Tensor, torch.Tensor],
    thresholds: dict[str, dict[str, float]],
) -> dict[str, dict]:
    report: dict[str, dict] = {}
    valid_y, valid_score = valid_outputs
    test_y, test_score = test_outputs
    for name, specification in thresholds.items():
        threshold = specification["threshold"]
        report[name] = {
            **specification,
            "valid": evaluate_scores(valid_y, valid_score, (valid_score >= threshold).long()),
            "test": evaluate_scores(test_y, test_score, (test_score >= threshold).long()),
        }
    return report


def print_metric_table(rows: list[tuple[str, dict[str, float]]]) -> None:
    print("\n[Metrics] Projection-score summary")
    print(f"  {'split':<8} {'AUC':>10} {'AUPRC':>10} {'F1@rate':>12}")
    for split, metrics in rows:
        print(
            f"  {split:<8} {metrics['auc']:>10.4f} "
            f"{metrics['auprc']:>10.4f} {metrics['f1_at_true_minority_rate']:>12.4f}"
        )
    print()

