"""Stage-1 VAE pretraining and Stage-2 VAE-Inf fine-tuning."""

from __future__ import annotations

from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

from .inference import evaluate_scores, infer_latent_score, sample_projection_vectors
from .models import vae_loss


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[File] Saved checkpoint: {path}")


def load_checkpoint(model, path: Path, device: torch.device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    print(f"[File] Loaded checkpoint: {path}")
    return model.to(device)


def train_vae_stage1(
    model,
    train_loader,
    eval_loader,
    epochs: int,
    lr: float,
    device: torch.device,
    output_path: Path,
) -> None:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = StepLR(optimizer, step_size=100, gamma=0.1)
    print("Starting [Stage 1] VAE pretraining")
    for epoch in range(1, epochs + 1):
        model.train()
        total = reconstruction_total = kl_total = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            reconstructed, mu, logvar = model(x)
            loss, reconstruction, kl = vae_loss(reconstructed, x, mu, logvar)
            loss.backward()
            optimizer.step()
            total += loss.item()
            reconstruction_total += reconstruction.item()
            kl_total += kl.item()

        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            eval_total = 0.0
            with torch.no_grad():
                for x, _ in eval_loader:
                    x = x.to(device)
                    reconstructed, mu, logvar = model(x)
                    eval_total += vae_loss(reconstructed, x, mu, logvar)[0].item()
            print(
                f"Epoch={epoch:03d} loss={total / len(train_loader):.4f} "
                f"recon={reconstruction_total / len(train_loader):.4f} "
                f"kl={kl_total / len(train_loader):.4f} "
                f"eval={eval_total / len(eval_loader):.4f}"
            )
        scheduler.step()
    save_checkpoint(model, output_path)


@torch.no_grad()
def compute_latent_stats(model, data_loader, device: torch.device):
    """Estimate the Wasserstein barycenter of majority encoder Gaussians."""

    model.eval()
    means: list[torch.Tensor] = []
    variances: list[torch.Tensor] = []
    for x, _ in data_loader:
        mu, logvar = model.encode(x.to(device))
        means.append(mu)
        variances.append(torch.exp(logvar))
    means_t = torch.cat(means)
    variances_t = torch.cat(variances)
    mu_overall = means_t.mean(dim=0)
    sigma_overall = torch.sqrt(variances_t.clamp(min=1e-8)).mean(dim=0).pow(2)
    return mu_overall, sigma_overall


def _latent_samples(mu: torch.Tensor, logvar: torch.Tensor, count: int) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    return mu.unsqueeze(0) + torch.randn(count, *std.shape, device=std.device) * std.unsqueeze(0)


def _projection_margin_loss(
    z_major: torch.Tensor,
    z_minor: torch.Tensor,
    mu_overall: torch.Tensor,
    sigma_overall: torch.Tensor,
    projections: torch.Tensor,
    alpha: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    samples_major, batch_major, _ = z_major.shape
    samples_minor, batch_minor, _ = z_minor.shape
    major = z_major.reshape(samples_major * batch_major, -1)
    minor = z_minor.reshape(samples_minor * batch_minor, -1)
    center = mu_overall @ projections.t()
    distance_major = ((major @ projections.t()) - center).pow(2)
    distance_minor = ((minor @ projections.t()) - center).pow(2)
    variances = (projections.pow(2) @ sigma_overall).clamp(min=1e-8)
    threshold = alpha * variances
    distance_major = distance_major.reshape(samples_major, batch_major, -1).mean(dim=0)
    distance_minor = distance_minor.reshape(samples_minor, batch_minor, -1).mean(dim=0)
    majority_loss = F.relu(distance_major - threshold).sum(dim=1).mean()
    minority_loss = F.relu(threshold - distance_minor).sum(dim=1).mean()
    return majority_loss + beta * minority_loss, majority_loss, minority_loss


def _freeze_decoder(model) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith(("decoder", "decoder_backbone", "decoder_out")):
            parameter.requires_grad_(False)


def _set_decoder_eval(model) -> None:
    for name, module in model.named_modules():
        if name.startswith(("decoder", "decoder_backbone", "decoder_out")):
            module.eval()


def _encoder_parameters(model):
    return (parameter for parameter in model.parameters() if parameter.requires_grad)


def train_stage2(
    model,
    train_major_loader,
    train_minor_loader,
    val_loader,
    mu_overall: torch.Tensor,
    sigma_overall: torch.Tensor,
    epochs: int,
    lr: float,
    alpha: float,
    beta: float,
    num_proj: int,
    num_samples: int,
    reconstruction_weight: float,
    device: torch.device,
    output_dir: Path,
    seed: int,
) -> Path:
    """Fine-tune the encoder using the VAE-Inf projection objective."""

    _freeze_decoder(model)
    optimizer = torch.optim.Adam(_encoder_parameters(model), lr=lr, weight_decay=1e-5)
    scheduler = StepLR(optimizer, step_size=80, gamma=0.1)
    minority_batches = cycle(train_minor_loader)
    best_auprc = -1.0
    best_path = output_dir / "stage2_best.pt"
    final_path = output_dir / "stage2_last.pt"
    early_stop_counter = 0
    projection_generator = torch.Generator(device=device)
    projection_generator.manual_seed(seed)
    print("\nStarting [Stage 2] VAE-Inf encoder fine-tuning")

    for epoch in range(1, epochs + 1):
        if early_stop_counter >= 30:
            print("Early stopping triggered.")
            break
        model.train()
        _set_decoder_eval(model)
        total = majority_total = minority_total = reconstruction_total = 0.0
        for x_major, _ in train_major_loader:
            x_minor, _ = next(minority_batches)
            x_major = x_major.to(device)
            x_minor = x_minor.to(device)
            reconstructed, mu_major, logvar_major = model(x_major)
            _, mu_minor, logvar_minor = model(x_minor)
            projections = sample_projection_vectors(
                mu_overall.size(0), num_proj, device, generator=projection_generator
            )
            regularization, majority_loss, minority_loss = _projection_margin_loss(
                _latent_samples(mu_major, logvar_major, num_samples),
                _latent_samples(mu_minor, logvar_minor, num_samples),
                mu_overall,
                sigma_overall,
                projections,
                alpha,
                beta,
            )
            reconstruction_loss = vae_loss(reconstructed, x_major, mu_major, logvar_major)[0]
            loss = regularization + reconstruction_weight * reconstruction_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            majority_total += majority_loss.item()
            minority_total += minority_loss.item()
            reconstruction_total += reconstruction_loss.item()

        scheduler.step()
        print(
            f"Epoch={epoch:03d} loss={total / len(train_major_loader):.4f} "
            f"major={majority_total / len(train_major_loader):.4f} "
            f"minor={minority_total / len(train_major_loader):.4f} "
            f"stage1={reconstruction_total / len(train_major_loader):.4f}"
        )
        y_true, y_score, y_pred = infer_latent_score(
            model,
            val_loader,
            mu_overall,
            sigma_overall,
            alpha,
            num_proj,
            num_samples,
            device,
            seed,
        )
        auprc = evaluate_scores(y_true, y_score, y_pred)["auprc"]
        if auprc > best_auprc:
            best_auprc = auprc
            save_checkpoint(model, best_path)
            early_stop_counter = 0
        else:
            early_stop_counter += 1

    save_checkpoint(model, final_path)
    return best_path if best_path.exists() else final_path

