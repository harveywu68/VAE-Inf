"""Command-line entry point for the camera-ready VAE-Inf implementation."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import sys
from typing import TextIO

import torch

from .config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    TCGA_TARGET_CLASS,
    TCGA_TARGET_DISEASE,
    build_config,
    canonical_dataset_name,
)
from .data import load_data
from .inference import (
    calibrate_thresholds,
    evaluate_calibration,
    evaluate_scores,
    infer_latent_score,
    print_metric_table,
)
from .models import build_model
from .training import (
    compute_latent_stats,
    load_checkpoint,
    set_seed,
    train_stage2,
    train_vae_stage1,
)


class _Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, message: str) -> int:
        for stream in self.streams:
            stream.write(message)
        return len(message)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VAE-Inf method.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["backdoor", "census", "creditcard", "tcga"],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--minority-proportion",
        type=float,
        default=1.0,
        help="Requested class-1 proportion in the tabular training split; 1 keeps all samples.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=200)
    parser.add_argument("--stage2-epochs", type=int, default=100)
    parser.add_argument("--stage1-lr", type=float, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--target-type-i-error", type=float, default=None)
    parser.add_argument("--target-type-ii-error", type=float, default=None)
    parser.add_argument("--force-stage1", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--stage2-checkpoint", type=Path, default=None)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if args.stage1_epochs <= 0 or args.stage2_epochs <= 0:
        raise ValueError("Epoch counts must be positive.")
    if args.stage2_checkpoint is not None and not args.eval_only:
        raise ValueError("--stage2-checkpoint requires --eval-only.")
    if args.stage2_checkpoint is not None and not args.stage2_checkpoint.exists():
        raise FileNotFoundError(args.stage2_checkpoint)

    config = build_config(args)
    set_seed(config.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    output_dir = config.result_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if canonical_dataset_name(config.dataset) == "tcga":
        print(f"[Task] TCGA class {TCGA_TARGET_CLASS}: {TCGA_TARGET_DISEASE}")

    loaders = load_data(config)
    train_loader, train_major_loader, train_minor_loader, val_loader, test_loader, input_dim = loaders
    model = build_model(config, input_dim).to(device)
    hyperparams = config.hyperparams
    stage1_path = output_dir / "stage1_vae.pt"

    if not args.eval_only and (args.force_stage1 or not stage1_path.exists()):
        train_vae_stage1(
            model,
            train_major_loader,
            val_loader,
            config.stage1_epochs,
            config.stage1_lr,
            device,
            stage1_path,
        )
    else:
        if not stage1_path.exists():
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {stage1_path}")
        load_checkpoint(model, stage1_path, device)

    mu_overall, sigma_overall = compute_latent_stats(model, train_major_loader, device)
    torch.save(
        {"mu_overall": mu_overall.cpu(), "sigma_overall": sigma_overall.cpu()},
        output_dir / "latent_stats.pt",
    )

    if args.eval_only:
        stage2_path = args.stage2_checkpoint or output_dir / "stage2_best.pt"
        if not stage2_path.exists():
            raise FileNotFoundError(f"Stage-2 checkpoint not found: {stage2_path}")
    else:
        stage2_path = train_stage2(
            model,
            train_major_loader,
            train_minor_loader,
            val_loader,
            mu_overall,
            sigma_overall,
            config.stage2_epochs,
            config.stage2_lr,
            hyperparams.alpha,
            hyperparams.beta,
            config.num_proj,
            config.num_samples,
            config.stage2_reconstruction_weight,
            device,
            output_dir,
            config.seed,
        )
    load_checkpoint(model, stage2_path, device)

    summary: dict[str, object] = {
        "experiment": {
            "dataset": canonical_dataset_name(config.dataset),
            "minority_proportion": config.minority_proportion,
            "tcga_target_class": TCGA_TARGET_CLASS if config.dataset == "tcga" else None,
            "tcga_target_disease": TCGA_TARGET_DISEASE if config.dataset == "tcga" else None,
            "latent_dim": hyperparams.latent_dim,
            "alpha": hyperparams.alpha,
            "beta": hyperparams.beta,
            "num_projections": config.num_proj,
            "num_latent_samples": config.num_samples,
            "stage1_checkpoint": str(stage1_path),
            "stage2_checkpoint": str(stage2_path),
        }
    }
    score_outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    metric_rows: list[tuple[str, dict[str, float]]] = []
    for split, loader in (
        ("train", train_loader),
        ("valid", val_loader),
        ("test", test_loader),
    ):
        y_true, y_score, y_pred = infer_latent_score(
            model,
            loader,
            mu_overall,
            sigma_overall,
            hyperparams.alpha,
            config.num_proj,
            config.num_samples,
            device,
            config.seed,
        )
        score_outputs[split] = (y_true, y_score)
        metrics = evaluate_scores(y_true, y_score, y_pred)
        summary[split] = metrics
        metric_rows.append((split, metrics))
    print_metric_table(metric_rows)

    if args.target_type_i_error is not None or args.target_type_ii_error is not None:
        thresholds = calibrate_thresholds(
            *score_outputs["valid"],
            args.target_type_i_error,
            args.target_type_ii_error,
        )
        summary["distribution_free_calibration"] = evaluate_calibration(
            score_outputs["valid"], score_outputs["test"], thresholds
        )

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
    print(f"Results saved to: {summary_path}")


def run() -> None:
    args = parse_args()
    config = build_config(args)
    if args.log:
        output_dir = config.result_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "run.log").open("w", encoding="utf-8") as log_file:
            with redirect_stdout(_Tee(sys.stdout, log_file)), redirect_stderr(
                _Tee(sys.stderr, log_file)
            ):
                _run(args)
    else:
        _run(args)


if __name__ == "__main__":
    run()

